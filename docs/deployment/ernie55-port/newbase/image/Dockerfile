# ERNIE-5.5 on the SM80 rc5 base: base image + ERNIE plugin + rc5_native compat
# + sink-capable Triton sparse MLA kernel. Build with build.sh, which stages
# payload/ from this repository and checks every file's sha256.
#
# Mirrors install_slice.sh (the path the M4 / needle runs used) step by step.
# ENTRYPOINT/CMD are inherited from the base on purpose: GPUStack overrides the
# entrypoint with `vllm serve ...`, exactly as for rep-backport-rc5-custom.
ARG BASE_IMAGE=swr.cn-central-221.ovaijisuan.com/reputationly/vllm-backport:arm64-sm80-dsv41-rc5-20261207-0ba926a0
FROM ${BASE_IMAGE}

COPY payload/ /tmp/ernie_payload/

RUN set -eux; \
    D=/usr/local/lib/python3.12/dist-packages; \
    P=/tmp/ernie_payload; \
    cd "$P" && sha256sum -c SHA256SUMS; \
    cd "$D" && rm -rf vllm_ernie && tar xzf "$P/vllm_ernie_pkg.tgz" && mv vllm_ernie_pkg vllm_ernie; \
    cp "$P/rc5_native.py" "$D/vllm_ernie/rc5_native.py"; \
    cp "$P/mtp_validation.py" "$D/vllm/model_executor/model_loader/mtp_validation.py"; \
    cp "$P/triton_mla_sparse_kernel.py" "$D/vllm/v1/attention/ops/triton_mla_sparse_kernel.py"; \
    cp "$P/triton_mla_sparse.py" "$D/vllm/v1/attention/backends/mla/triton_mla_sparse.py"; \
    bash "$P/mend_dist.sh"; \
    python3 "$P/regpatch.py" "$D"; \
    python3 "$P/hook_rc5.py" "$D/vllm_ernie/__init__.py"; \
    for f in rc5_native.py:vllm_ernie/rc5_native.py \
             triton_mla_sparse_kernel.py:vllm/v1/attention/ops/triton_mla_sparse_kernel.py \
             triton_mla_sparse.py:vllm/v1/attention/backends/mla/triton_mla_sparse.py \
             mtp_validation.py:vllm/model_executor/model_loader/mtp_validation.py; do \
      a=$(sha256sum "$P/${f%%:*}" | cut -d' ' -f1); b=$(sha256sum "$D/${f#*:}" | cut -d' ' -f1); \
      [ "$a" = "$b" ] || { echo "INSTALL MISMATCH $f"; exit 1; }; \
    done; \
    grep -q "_rc5_native.apply()" "$D/vllm_ernie/__init__.py"; \
    grep -q "Ernie5_5_MoeForCausalLM" "$D/vllm/model_executor/models/registry.py"; \
    python3 -c "import vllm_ernie.rc5_native as m; print('compat import ok', m.__file__)"; \
    rm -rf "$P"
