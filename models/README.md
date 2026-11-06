# Models

把 Qwen3.5 的 Q4_0 GGUF 放在本目录：

```text
Qwen3.5-2B-runtime-fast.gguf
Qwen3.5-4B-runtime-fast.gguf
```

默认文件名可以在 `config.env` 里改：

```bash
MODEL_2B=your-2b.gguf
MODEL_4B=your-4b.gguf
```

模型不从 Git 仓库分发；请使用比赛提供的模型转换/量化脚本生成，或从官方模型仓库获取后自行转换。

建议记录：

```bash
sha256sum *.gguf > SHA256SUMS
```
