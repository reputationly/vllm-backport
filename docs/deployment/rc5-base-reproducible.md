# rc5 底座的可复现构建

线上所有模型在用的 `swr.cn-central-221.ovaijisuan.com/reputationly/vllm-backport:arm64-sm80-dsv41-rc5-20261207-0ba926a0`
(`sha256:61c18c529e8d`)是手工叠出来的。它的内容如下:

- `.so` 来自 2026-12-02 在 gpu12 上的一次全量编译。编译用的源码和本分支起点 `0ba926a00d` 的 `csrc/ cmake/ requirements/ CMakeLists.txt setup.py` 完全一致。
- `vllm/` 下的 Python 文件和 `0ba926a00d` 逐字节一致。
- 12-03 用 `pip --no-deps` 手工加装了 `mooncake-transfer-engine-cuda13==0.3.14` 和 `lmcache==0.5.9`。
- 包目录里还混进了几个无用目录(`docker/docs/rust/tests/vllm-rs`)。

本分支(`release/rc5`)只改构建脚本,不改 vLLM 代码,用来从 git 重新编出一个等价的底座。

## 和 12-02 那次构建的区别

12-02 那次构建依赖 gpu12 上一份没提交的 `docker/Dockerfile` 改动。现在这些改动都变成了 build-arg,默认值保持上游行为不变:

| build-arg | 作用 | rc5 构建用的值 |
|---|---|---|
| `PYPI_EXTRA_INDEX_URLS` | 替换写死的 `https://pypi.org/simple`,空格分隔可以给多个 | 本地 wheelhouse 和阿里云 |
| `CARGO_REGISTRY_MIRROR` / `RUSTUP_DIST_SERVER` / `RUSTUP_UPDATE_ROOT` | rust 依赖走镜像源 | 阿里云 crates 和 rsproxy |
| `CARGO_NET_GIT_FETCH_WITH_CLI` | cargo 的 git 依赖改用 git CLI 拉取,这样 `local/builder-gh` 里的 gh-proxy `insteadOf` 能生效(用 libgit2 直连 github 会 SSL 失败) | `true` |
| `INSTALL_EP_KERNELS` | 是否编 DeepEP(只支持 Hopper/Blackwell) | `false` |
| `INSTALL_LMCACHE` | 是否从源码编 wtdcode/LMCache;为 false 时整个 lmcache-build 阶段跳过 | `false` |
| `FLASHINFER_PREFETCH_CUBINS` | 是否预取 flashinfer cubin(要访问外网) | `false`(12-02 那次这一步实际也失败跳过了) |
| `EXTRA_PYPI_PACKAGES` | 额外装的锁定版本包,带 `--no-deps` | mooncake 和 lmcache,版本同上 |
| `UV_CONSTRAINTS_FILE` | 给运行时侧所有 uv/pip 安装加约束文件(builder 侧的 venv 不进镜像,不约束) | `docker/constraints/rc5-arm64-sm80.txt` |

另外在安装 requirements 之前先装 `z3-solver`:tilelang 在 aarch64 上要从源码编,编译时需要它。12-02 那次的快照里也有这一步。

**为什么要锁版本。** 12-02 那次构建中,本地 wheelhouse 里没有的包都是现从阿里云解析的。今天重编会解析到更新的版本。
`docker/constraints/rc5-arm64-sm80.txt` 是线上镜像 `pip list --format=freeze` 的结果(去掉了 vllm 一行),所以运行时依赖会锁到和线上一模一样。
这个约束文件会以 `UV_CONSTRAINT`/`PIP_CONSTRAINT` 的形式留在镜像里。这样在它上面叠层时,依赖不会被悄悄升级;如果冲突,会直接报错。

## 在 gpu12 上构建

需要的前置条件(gpu12 上都已具备):

- 两个本地基座 `local/builder-gh`(`3c387cce46f3`)和 `local/nvidia-cuda:13.0.3-base-ubuntu24.04-cn`(`93c0182e1dea`)。它们由 `docker/Dockerfile.cn-bases` 派生;`builder-gh` 在此基础上多了一条 git `insteadOf` gh-proxy 配置。
- 本地 wheelhouse `/root/m31/findlinks`。它的 `simple/` 由 `docker/cn/mkindex.py` 生成。

构建步骤:

```bash
# 1. 起本地 wheelhouse 索引(12-02 那次用的就是 8927 端口)
cd /root/m31/findlinks && nohup python3 -m http.server 8927 >/root/findlinks_8927.log 2>&1 &

# 2. 构建(源码目录是 release/rc5 的 clone;MAX_JOBS 不超过 48,给同机的 TTS 留 CPU)
cd /root/vllm-rc5
export PUSH=0 MAX_JOBS=48 NVCC_THREADS=1 TORCH_CUDA_ARCH_LIST=8.0
export BUILD_BASE_IMAGE=local/builder-gh
export FINAL_BASE_IMAGE=local/nvidia-cuda:13.0.3-base-ubuntu24.04-cn
export GET_PIP_URL=file:///opt/get-pip-cn.py
export DEADSNAKES_MIRROR_URL=https://mirrors.aliyun.com
export PIP_INDEX_URL=http://10.0.0.169:8927/simple/
export PYPI_EXTRA_INDEX_URLS="http://10.0.0.169:8927/simple/ https://mirrors.aliyun.com/pypi/simple/"
export PYTORCH_CUDA_INDEX_BASE_URL=https://download.pytorch.org/whl
export CARGO_REGISTRY_MIRROR=sparse+https://mirrors.aliyun.com/crates.io-index/
export RUSTUP_DIST_SERVER=https://rsproxy.cn RUSTUP_UPDATE_ROOT=https://rsproxy.cn/rustup
export CARGO_NET_GIT_FETCH_WITH_CLI=true
export UV_HTTP_TIMEOUT=600 UV_HTTP_RETRIES=10
export INSTALL_LMCACHE=false INSTALL_EP_KERNELS=false FLASHINFER_PREFETCH_CUBINS=false
export EXTRA_PYPI_PACKAGES="mooncake-transfer-engine-cuda13==0.3.14 lmcache==0.5.9"
export UV_CONSTRAINTS_FILE=docker/constraints/rc5-arm64-sm80.txt
export VERSION_TAG=arm64-sm80-base-rc5-0ba926a0 FLOATING_TAG=
BUILD_TARGET=base bash docker/build_base_aarch64.sh   # 第一趟:只建 builder 侧,避免并行阶段抢 uv 缓存锁
bash docker/build_base_aarch64.sh                     # 第二趟:vllm-openai
```

`FLOATING_TAG=` 设成空,是为了不覆盖 app 流水线正在用的 `arm64-sm80-base`。

## 验收

```bash
docker/verify_rc5_base.sh \
  crpi-xzr81d0490mc3794.cn-shanghai.personal.cr.aliyuncs.com/reputationly/vllm-backport:arm64-sm80-base-rc5-0ba926a0 \
  swr.cn-central-221.ovaijisuan.com/reputationly/vllm-backport:arm64-sm80-dsv41-rc5-20261207-0ba926a0
```

要求以下五项全部 PASS:

- `python-tree`
- `pip-list`
- `so-set`
- `runtime`
- `sm80`

`.so` 是重新编出来的,二进制不会和线上逐字节相同,所以只比较文件集合。

## 推送

只推 `arm64-sm80-base-rc5-0ba926a0` 这一个 tag。ACR 凭据在 manager 上;推送时临时放进一个单独的 `DOCKER_CONFIG` 目录,推完删掉,不写进 gpu12 自己的 docker 配置。

验收通过后,再用 "Sync base image (ACR -> Docker Hub)" 流水线同步到 Docker Hub。

其他线上模型在各自做完性能验证之前,继续用原来的 rc5 镜像。

## 构建记录

2026-12-11,在 gpu12 上从 `870bc3853a` 构建:

- 推送到 `crpi-xzr81d0490mc3794.cn-shanghai.personal.cr.aliyuncs.com/reputationly/vllm-backport:arm64-sm80-base-rc5-0ba926a0`,manifest digest 为 `sha256:59a4d0e7b9fadaaede92de91b01db613a6eeccc70eb1f40c005380f9bff65f0f`。
- `verify_rc5_base.sh` 五项全部 PASS。线上镜像里多出的 4973 个文件全是 macOS 的 `._*` 残留,已在比对时排除。
- 在 A100 上冒烟通过:`rms_norm` 自定义算子误差为 0,`import mooncake, lmcache` 正常。

构建中发现,`0ba926a00d` 上的 `rust/` 编译不过:replay 提交 `21cdd55553` 删掉了 `ChatMessage::Custom` 分支,但这个枚举其实有该成员。线上的 `vllm-rs` 是用还保留这个分支的快照编出来的,所以本分支 revert 了那个提交,让 `rust/` 和快照完全一致。
