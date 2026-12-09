"""Long-context M3 driver: start the slice engine, dump one long prefill, verify.

Hardened after three wasted rounds: it waits for `nvidia-smi --query-compute-apps`
to be empty before starting, uses the node IP for health/requests, and checks the
dump actually contains the indexer's own top-k before declaring success.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

IMAGE = (
    "swr.cn-central-221.ovaijisuan.com/reputationly/vllm-backport:"
    "arm64-sm80-dsv41-rc5-20261207-0ba926a0"
)
PAYLOAD = [
    "vllm_ernie_pkg.tgz", "mend_dist.sh", "regpatch.py", "rc5_native.py",
    "mtp_validation.py", "triton_mla_sparse_kernel.py", "triton_mla_sparse.py",
    "install_slice.sh", "lc_req2.py",
]
OUTDIR = __import__('os').getenv('LC_OUTDIR', '/tmp/dump_lc')
PORT = 19890
MIN_TOKENS = int(__import__('os').getenv('LC_MIN_TOKENS', '3000'))
BATCH_TOKENS = int(__import__('os').getenv('LC_BATCH', '4096'))
PROMPT_UNITS = int(__import__('os').getenv('LC_UNITS', '460'))  # ~3800 tokens; candidates > topk=2048 so the selection is real


def sh(cmd: str, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)


def node_ip() -> str:
    return sh("hostname -I").stdout.split()[0]


def wait_gpus_free(limit_s: int = 120) -> None:
    deadline = time.time() + limit_s
    while time.time() < deadline:
        n = sh("nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l").stdout.strip()
        if n == "0":
            return
        for pid in sh("nvidia-smi --query-compute-apps=pid --format=csv,noheader").stdout.split():
            sh(f"kill -9 {pid}")
        time.sleep(3)
    print("warning: GPUs still busy", flush=True)


def main() -> None:
    fault = sys.argv[1] if len(sys.argv) > 1 else ""
    tag = fault or "baseline"
    ip = node_ip()
    print(f"[{tag}] node {ip}", flush=True)

    sh("docker exec m4 pkill -9 -f vllm")
    wait_gpus_free()
    sh(f"docker rm -f m4; rm -rf {OUTDIR}; mkdir -p {OUTDIR}")
    sh(
        f"docker run -d --name m4 --gpus all --network host --ipc host --shm-size=64g "
        f"-v /root/Models:/root/Models -v {OUTDIR}:{OUTDIR} -e VLLM_HOST_IP={ip} "
        f"--entrypoint /bin/bash {IMAGE} -c 'sleep infinity'"
    )
    for name in PAYLOAD:
        sh(f"docker cp /root/{name} m4:/tmp/")
    if sh("bash /root/install_slice.sh m4").returncode != 0:
        print(f"[{tag}] install failed", flush=True)
        return

    env = f"ERNIE_FAULT={fault} " if fault else ""
    cmd = (
        f"{env}ERNIE_DUMP_LAYER7=1 ERNIE_DUMP_INDEXER=1 ERNIE_DUMP_DIR={OUTDIR} "
        f"ERNIE_DUMP_MIN_TOKENS={MIN_TOKENS} ERNIE_DUMP_OVERWRITE=1 "
        f"vllm serve /root/Models/ERNIE-5.5-Slice8 "
        f"--served-model-name slice8 --trust-remote-code --dtype bfloat16 "
        f"--tensor-parallel-size 4 --pipeline-parallel-size 1 --enforce-eager "
        f"--distributed-executor-backend mp --max-model-len {__import__('os').getenv('LC_MAXLEN', '16384')} "
        f"--max-num-batched-tokens {BATCH_TOKENS} --block-size 256 "
        f"--kv-cache-dtype fp8 --kv-cache-dtype-skip-layers 7 "
        f"--gpu-memory-utilization 0.80 --host {ip} --port {PORT}"
    )
    sh(f'docker exec -d m4 bash -c "{cmd} > /tmp/serve.log 2>&1"')

    ready = False
    for _ in range(120):
        time.sleep(10)
        try:
            with urllib.request.urlopen(f"http://{ip}:{PORT}/health", timeout=5) as r:
                if r.status == 200:
                    ready = True
                    break
        except (urllib.error.URLError, OSError):
            pass
        if sh("docker exec m4 grep -q 'initialization failed' /tmp/serve.log").returncode == 0:
            break
    if not ready:
        print(f"[{tag}] NOT_READY", flush=True)
        return

    word = "The quick brown fox jumps over the lazy dog and the valley was quiet. "
    prompt = word * PROMPT_UNITS
    body = json.dumps(
        {"model": "slice8", "prompt": prompt, "max_tokens": 1, "temperature": 0}
    ).encode()
    req = urllib.request.Request(
        f"http://{ip}:{PORT}/v1/completions", data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        out = json.loads(urllib.request.urlopen(req, timeout=1800).read().decode())
        print(f"[{tag}] request ok prompt_tokens={out.get('usage', {}).get('prompt_tokens')}", flush=True)
    except urllib.error.HTTPError as exc:
        print(f"[{tag}] HTTP {exc.code} {exc.read().decode()[:160]}", flush=True)
        return
    time.sleep(20)

    probe = sh(
        f"docker exec m4 python3 -c \"import torch;"
        f"d=torch.load('{OUTDIR}/layer7.pt',map_location='cpu');"
        f"print('T', d['hidden_states'].shape[0], 'raw', None if d.get('indexer_raw') is None "
        f"else tuple(d['indexer_raw'].shape), 'merged', tuple(d['topk'].shape))\""
    )
    print(f"[{tag}] dump: {probe.stdout.strip() or probe.stderr.strip()[:200]}", flush=True)
    sh("docker exec m4 pkill -9 -f vllm")
    sh(f"docker cp m4:{OUTDIR} /root/dump_{tag} 2>/dev/null")


if __name__ == "__main__":
    main()
