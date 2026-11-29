# K1 板端定版 · 2026-11-29

Qwen3.5-2B 和 Qwen3.5-4B 在进迭时空 K1 上使用 CPU/RVV 本地推理。此版包含板端运行包、Web 界面、模型准备说明、实验实现和可核对的原始记录。通用 Linux 与 VM 的入口见仓库根目录。

## 原板启动

从 [K1 定版 Release](https://github.com/weijianguizhou/deepark/releases/tag/k1-2026.11.29) 下载 `deepark-k1-2026.11.29-riscv64.tar.gz` 和 `SHA256SUMS.txt`。在 K1 Linux 上执行以下命令。

```bash
sha256sum -c SHA256SUMS.txt
tar -xzf deepark-k1-2026.11.29-riscv64.tar.gz
bash k1-runtime/launch.sh 2B /path/Qwen3.5-2B-runtime-fast.gguf
```

浏览器访问 `http://127.0.0.1:8080/`。需要在同一局域网的另一台机器访问时，在启动参数中加 `--host 0.0.0.0`，并用板端地址打开页面。进程前台运行，按 `Ctrl+C` 停止。切换到 4B 时先退出 2B，再以 `4B` 和对应 GGUF 路径运行。两个型号均使用八核、`ngl=0` 和 4K 默认上下文，日常档启用 MTP2。2B 的 K/V 缓存为 Q4/Q8，4B 为 Q4/Q4。

运行包提供已在原板验证的 RISC-V Linux 二进制和项目模块。可执行文件依赖该平台的 glibc、libstdc++ 和 libgomp。GGUF 权重单独准备。先下载官方 [2B 权重](https://huggingface.co/Qwen/Qwen3.5-2B) 和 [4B 权重](https://huggingface.co/Qwen/Qwen3.5-4B)，再按仓库根目录的 `download_models.sh` 与 `convert_and_quantize.sh` 将权重转为 F16 GGUF，继而量化为 Q4_0。已有兼容的 GGUF 时可直接指定路径。

## 测试口径

| 数据 | 工作负载 | 基线 | 优化版 |
| --- | --- | ---: | ---: |
| 正式双模型对照 | 2B 固定 512 输入／128 输出，单路解码 | 3.220 | 5.516 |
| 正式双模型对照 | 4B 固定 512 输入／128 输出，单路解码 | 1.431 | 2.822 |
| Q8 打包配对复测 | 2B 重复文本 512／128，单路解码 | 19.70 | 20.87 |
| Q8 打包配对复测 | 2B 自然提示 41／128，单路解码 | 4.58 | 4.65 |
| Q8 打包配对复测 | 上述自然提示的预填充 | 20.44 | 24.62 |

单位为 token/s。正式对照使用 8 GiB cgroup，含 1 GiB 预留，关闭 swap。Q8 配对复测来自原 16 GB 开发板独占八核测试，重复样本使用 63-token 共识查找，自然提示使用 MTP2。两个口径分别计算，固定重复文本的 24 和 30 token/s 目标仍未达到。详细值和定义见 [metrics.json](metrics.json)。

固定样本可切换 `--profile repeat-base` 和 `--profile repeat-rvv`，用相同的 512 个输入 token、128 个输出 token、空前缀缓存及相同采样配置比较。原始包保存每条请求 token ID、原生时间、算子实现、构建口径和交错测试记录。`repeat-rvv` 是独立实验档。`daily` 用于板端网页问答。

运行包的原板复核覆盖 2B `daily`、4B `daily` 和 2B `repeat-rvv`。三种模式均通过健康接口和 Web 页面加载，并完成一次短问答。见 [smoke-test.json](smoke-test.json)。

## 归档结构

- `bin/` 与 `experiments/` 包含运行时与加载模块。
- `webui/` 包含本地 Web 界面。
- `docs/` 包含正式技术报告、统一基线实测及板端复核记录。
- `research/` 包含 RVV Q8 打包、混合矩阵算子、数值验证及最新实验原始证据。已有 VM 与源码快照继续保存在仓库根目录。

赛题见 [中国电子学会 RISC-V 大赛](https://rv.cie.org.cn/direction?id=4)。
