# VM / Generic Linux Deployment

这是给**虚拟机或普通 Linux 机器**用的部署入口，不是 K1 板卡的 `deploy.sh` 替代品。

## 适用环境

- Ubuntu 22.04/24.04，x86_64 或 riscv64；
- 8GB 内存起步，2B/4B 都可跑；4B 32K 建议 8GB 以上；
- `cmake`、`g++`/`gcc`、`make`、`curl`；
- 模型：Qwen3.5-2B/4B 的 Q4_0 GGUF（不随脚本分发）。

> 在 x86 VM 上性能不能代表 K1；GDN/shortlist 是 RISC-V 板端模块，x86 默认关闭。
> 8GB VM 也不等于物理 8GB K1 板。

## 快速开始

```bash
cd vm
cp config.env.example config.env
$EDITOR config.env

./deploy-vm.sh setup --install
./deploy-vm.sh doctor
./deploy-vm.sh build --source ../source/llama.cpp-6df9f75-k1.tar.gz
./deploy-vm.sh run --profile fast
./deploy-vm.sh status
./deploy-vm.sh stop
```

如果源码不在默认位置，用：

```bash
./deploy-vm.sh build --source /path/to/llama.cpp
# 或
./deploy-vm.sh build --source /path/to/llama.cpp-6df9f75-k1.tar.gz
```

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

模型不放进 Git；可用 `models/README.md` 里的说明从官方转换/量化流程生成。

## 目录

```text
vm/
  deploy-vm.sh
  config.env.example
  models/README.md
  README.md
```

`build/`、`run/`、`models/*.gguf`、`config.env` 已在 `.gitignore` 中排除。

## 已知限制

- `deploy-vm.sh` 不包含 K1 的 `libgdn_fused.so`/`libshortlist.so`；它们是 RISC-V 板端构建，x86 不能加载。
- 包内 `deploy-8g.sh`/外部 8G 优化栈不是本脚本的一部分；本脚本只负责通用 VM 构建/启动。
- 8GB cgroup 测试只能说明内存上限，不是物理 8GB 板验收。
