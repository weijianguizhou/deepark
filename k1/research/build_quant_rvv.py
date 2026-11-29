"""Build paired scalar and exact-RVV Q8 activation packing in one module."""
import json
import subprocess
from pathlib import Path


def main():
    root = Path.home() / "bench/startup_repack_20261105"
    baseline = (root / "repack_startup.cpp").read_text()
    original = "    ggml_quantize_mat_q8_0_4x1(x, vy, n_per_row);"
    entry = '''    static const bool rvv_enabled = std::getenv("QWEN_Q8_PACK_RVV") != nullptr;
    if (rvv_enabled && qwen_quantize_four_q8_rvv(x, vy, n_per_row)) return;
''' + original
    if baseline.count(original) != 1:
        raise ValueError("unexpected Q8_0 interleaved packing entry")
    source = Path("repack-quant-rvv.cpp").resolve()
    declaration = '#include <cstdlib>\n#include <cstdint>\nextern "C" bool qwen_quantize_four_q8_rvv(const float *, void *, int64_t);\n'
    source.write_text(declaration + baseline.replace(original, entry, 1))
    compile_step, link_step, _ = json.loads((root / "build-commands.json").read_text())
    obj = str(Path("repack-quant-rvv.o").resolve())
    compile_step = [str(source) if arg.endswith("/repack_startup.cpp") else arg for arg in compile_step]
    compile_step[-1] = obj
    link_step = [obj if arg.endswith("/repack_startup.o") else arg for arg in link_step]
    link_step.insert(-2, str(Path("quant_rvv.cpp").resolve()))
    link_step[-1] = str(Path("libq8-pack-rvv.so").resolve())
    Path("build-quant-rvv-command.json").write_text(json.dumps([compile_step,link_step], indent=2))
    for step in (compile_step, link_step):
        subprocess.run(step, check=True)


if __name__ == "__main__":
    main()
