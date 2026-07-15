# Youtu-VL ncnn validation — 2026-07-15

The build below was reproduced from the clean `TencentCloudADP/youtu-vl` fork
branch with the deployment code under `ncnn/`.

## Windows 11

- MSYS2 UCRT64 GCC 16.1.0
- CMake 4.4.0 and Ninja
- ncnn 20260715, Zlib 1.3.2

```text
[9/9] Linking CXX executable cpp/youtu_ncnn_decode_runner.exe
1/2 Test #1: youtu_ncnn_runner_help ........... Passed
2/2 Test #2: youtu_utf8_subprocess_py ......... Passed
100% tests passed, 0 tests failed out of 2
```

The compiler emitted one warning inside the upstream `ncnn/src/stb_image.h`;
the Youtu-VL sources themselves compiled without warnings.

## Ubuntu 24.04 / WSL2

- GCC 13.3.0
- CMake 3.28.3 and Ninja
- ncnn 20260715, Zlib 1.3

```text
[9/9] Linking CXX executable cpp/youtu_ncnn_decode_runner
1/2 Test #1: youtu_ncnn_runner_help ........... Passed
2/2 Test #2: youtu_utf8_subprocess_py ......... Passed
100% tests passed, 0 tests failed out of 2
```

## Retained full-checkpoint parity artifact

`assets/youtu_vl_test/e2e_token_parity_smoke.json` is a raw result retained
from the referenced runtime's earlier 4B FP32 run. It is labeled separately
because the 20 GB model package was not rerun during this clean-fork build.

- JSON SHA-256: `45941c11924fd0f11072dcaef94aeb58b23ab1ac0be9ddc8515581193bbce488`
- input image SHA-256: `dea9e7ef97386345f7cff32f9055da4982da5471c48d575146c796ab4563b04e`
- model: `tencent/Youtu-VL-4B-Instruct`, FP32 CPU
- prompt: `Describe this image in one sentence.`
- prompt IDs: exact match, 136 tokens
- generated IDs: exact match, `[10392, 5240, 1896]`
- decoded text: exact match, `Two tabby`

The JSON preserves runtime versions, both complete prompt-ID arrays, both
generated-ID arrays, decoded outputs, and separate PyTorch/ncnn timings.
