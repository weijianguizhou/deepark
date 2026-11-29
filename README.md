# VM / Generic Linux Deployment

K1 原板部署与实机基线见 [K1 板端定版](k1/README.md)。

这是给**虚拟机或普通 Linux 机器**用的可运行部署包，不是 K1 板卡 `deploy.sh` 的替代品。

## 适用环境

- Ubuntu 22.04/24.04，x86_64 或 riscv64；
- 8GB 内存起步；4B 32K 建议 8GB 以上；
- `cmake`、`g++`/`gcc`、`make`、`curl`、Python 3；
- 模型：Qwen3.5-2B/4B，脚本可从官方仓库下载并转换/量化。

> 在 x86 VM 上性能不能代表 K1；GDN/shortlist 是 RISC-V 板端模块，x86 默认关闭。
> 8GB VM 也不等于物理 8GB K1 板。

## 一键部署

```bash
git clone https://github.com/weijianguizhou/deepark.git
cd deepark
cp config.env.example config.env
$EDITOR config.env
./bootstrap.sh
```

`bootstrap.sh` 会依次执行：

1. `setup --install`：检查/安装构建依赖；
2. `build`：从 `source/llama.cpp-6df9f75-k1.tar.gz` 构建 `llama-server`、`llama-bench`、`llama-quantize`；
3. `download_models.sh`：从官方仓库下载 `Qwen/Qwen3.5-2B`、`Qwen/Qwen3.5-4B`；
4. `convert_and_quantize.sh`：转 F16 GGUF，再量化到 Q4_0；
5. `run --profile fast`：启动服务。

下载/转换/量化数据量较大，首次执行会较久。已有模型时可跳过对应步骤，手工执行：

```bash
./deploy-vm.sh setup --install
./deploy-vm.sh doctor
./deploy-vm.sh build --source ./source/llama.cpp-6df9f75-k1.tar.gz
./deploy-vm.sh run --profile fast
./deploy-vm.sh status
./deploy-vm.sh stop
```

## 模型部署（一键流程已包含）

`bootstrap.sh` 按以下顺序部署模型，不需要手工先放模型：

1. `models/` 已有 2B/4B GGUF：直接使用；
2. 设置了 `MODELS_TARBALL=/path/models.tar.gz`：自动解包到 `models/`；
3. 两者都没有：调用 `download_models.sh` 下载官方仓库，再调用 `convert_and_quantize.sh` 生成 Q4_0。

如果官方 VM 访问不了 GitHub/HuggingFace，把包含 `models/` 的自包含包（例如 `merge_package_20261106.tar.gz`）放到仓库根目录，设置：

```bash
MODELS_TARBALL=./merge_package_20261106.tar.gz ./bootstrap.sh
```

## 模型下载与转换

官方仓库（对话版，官方命名没有 `-Instruct` 后缀）：

- `Qwen/Qwen3.5-2B`
- `Qwen/Qwen3.5-4B`

```bash
./download_models.sh          # 默认 HF_ENDPOINT=https://hf-mirror.com
./convert_and_quantize.sh     # F16 -> Q4_0，输出到 models/
```

如果网络可达 huggingface.co：

```bash
HF_ENDPOINT=https://huggingface.co ./download_models.sh
```

也可手工放置已转换的 GGUF 到 `models/`，文件名在 `config.env` 中配置。

## Profile

| profile | 模型 | 线程 | ctx | MTP |
|---|---|---:|---:|---|
| `fast` | 2B | min(8,nproc) | 4096 | 开，draft 1 |
| `fastlong` | 2B | 6/6 | 4096 | 开，draft 1 |
| `fast4b` | 4B | 6/6 | 4096 | 开，draft 1 |
| `long` | 2B | 8/8 | 32768 | 关 |
| `mtp4b` | 4B | 8/8 | 4096 | 开，draft 3 |
| `bench` | 2B | min(8,nproc) | 4096 | — |

MTP 长上下文策略按实机结果：**8K 可开，≥12K 关闭**；`long` 默认关闭，可用 `--mtp` 覆盖。

## 常用参数

```bash
./deploy-vm.sh run --profile fast4b --threads 6 --ctx 8192 --port 8081
./deploy-vm.sh run --profile long --kv q4_0 --ubatch 64
./deploy-vm.sh run --profile fast --no-mtp
./deploy-vm.sh run --profile fast --extra "--metrics"
```

`--model` 可指定任意 GGUF；`--model-dir` 可指定模型目录。

## 模型放置

```text
vm/models/
  Qwen3.5-2B-runtime-fast.gguf
  Qwen3.5-4B-runtime-fast.gguf
```

模型不放进 Git；由 `download_models.sh` + `convert_and_quantize.sh` 生成，或手工放入。

## 交付文档

- `docs/模型转换与部署说明.md`
- `docs/baseline与优化版测试报告.md`
- `docs/框架改造设计说明.md`
- `docs/性能对比主表.md`
- `docs/交付总览.md`

源码与补丁：

- `source/llama.cpp-6df9f75-k1.tar.gz`（官方 fork + 3 个交付改动）
- `patches/current_worktree_2026-11-02.diff`

## 目录

```text
deepark/
  bootstrap.sh
  deploy-vm.sh
  download_models.sh
  convert_and_quantize.sh
  config.env.example
  models/README.md
  source/
  patches/
  docs/
  README.md
```

`build/`、`run/`、`models/*.gguf`、`config.env` 已在 `.gitignore` 中排除。

## 已知限制

- `deploy-vm.sh` 不包含 K1 的 `libgdn_fused.so`/`libshortlist.so`；它们是 RISC-V 板端构建，x86 不能加载。
- 8GB cgroup 测试只能说明内存上限，不是物理 8GB 板验收。
- x86 VM 的 token/s 不能与 K1 实机数字混用。
