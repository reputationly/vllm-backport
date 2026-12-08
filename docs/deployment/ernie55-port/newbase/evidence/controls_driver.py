"""Run the M3-e negative controls without shell quoting hazards.

Usage (on a node that has the payload in /root):
    python3 controls_driver.py sink_off indexer_off

For each fault it recreates the container, installs the payload, starts the
engine, waits for /health on the node IP, requests token logprobs for the long
prompt, and writes /root/m3i_<fault>.json. Nothing is deleted on failure, so the
serve log stays available at <container>:/tmp/serve.log.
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
PORT = 19970
PAYLOAD = [
    "vllm_ernie_pkg.tgz",
    "mend_dist.sh",
    "regpatch.py",
    "rc5_native.py",
    "mtp_validation.py",
    "triton_mla_sparse_kernel.py",
    "triton_mla_sparse.py",
    "install_slice.sh",
]
SERVE_ARGS = [
    "vllm", "serve", "/root/Models/ERNIE-5.5-Slice8",
    "--served-model-name", "slice8",
    "--trust-remote-code",
    "--dtype", "bfloat16",
    "--tensor-parallel-size", "4",
    "--pipeline-parallel-size", "1",
    "--enforce-eager",
    "--distributed-executor-backend", "mp",
    "--max-model-len", "4096",
    "--block-size", "256",
    "--kv-cache-dtype", "fp8",
    "--kv-cache-dtype-skip-layers", "7",
    "--gpu-memory-utilization", "0.80",
]


def sh(cmd: str, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, **kwargs)


def node_ip() -> str:
    return sh("hostname -I").stdout.split()[0]


def wait_health(ip: str, container: str, timeout_s: int = 1500) -> bool:
    deadline = time.time() + timeout_s
    url = f"http://{ip}:{PORT}/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            pass
        if sh(f"docker exec {container} grep -q 'initialization failed' /tmp/serve.log").returncode == 0:
            return False
        time.sleep(10)
    return False


def run_one(fault: str, ip: str, container: str) -> None:
    print(f"[{fault}] recreating container", flush=True)
    sh(f"docker rm -f {container}")
    sh(
        f"docker run -d --name {container} --gpus all --network host --ipc host "
        f"--shm-size=32g -v /root/Models:/root/Models -e VLLM_HOST_IP={ip} "
        f"--entrypoint /bin/bash {IMAGE} -c 'sleep infinity'"
    )
    for name in PAYLOAD:
        sh(f"docker cp /root/{name} {container}:/tmp/")
    if sh(f"bash /root/install_slice.sh {container}").returncode != 0:
        print(f"[{fault}] install failed", flush=True)
        return

    env = "" if fault == "baseline" else f"ERNIE_FAULT={fault} "
    cmd = " ".join(SERVE_ARGS + ["--host", ip, "--port", str(PORT)])
    sh(
        f"docker exec -d {container} bash -c "
        f"\"{env}{cmd} > /tmp/serve.log 2>&1\""
    )
    if not wait_health(ip, container):
        print(f"[{fault}] NOT_READY (see {container}:/tmp/serve.log)", flush=True)
        return
    if fault != "baseline":
        applied = sh(f"docker exec {container} grep -c 'fault injected: {fault}' /tmp/serve.log")
        if applied.stdout.strip() in ("", "0"):
            print(f"[{fault}] FAULT_NOT_APPLIED", flush=True)
            return

    prompt = open("/root/prompt_long.txt").read()
    body = json.dumps(
        {
            "model": "slice8",
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 0,
            "echo": True,
            "logprobs": 5,
        }
    ).encode()
    req = urllib.request.Request(
        f"http://{ip}:{PORT}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        payload = resp.read().decode()
    open(f"/root/m3i_{fault}.json", "w").write(payload)
    lp = json.loads(payload)["choices"][0]["logprobs"]["token_logprobs"]
    print(f"[{fault}] OK tokens={len(lp)} sum={sum(x for x in lp if x is not None):.4f}", flush=True)


def main() -> None:
    faults = sys.argv[1:] or ["baseline"]
    ip = node_ip()
    print(f"node ip {ip}", flush=True)
    for fault in faults:
        run_one(fault, ip, f"m3ctl_{fault}")
        sh(f"docker rm -f m3ctl_{fault}")


if __name__ == "__main__":
    main()
