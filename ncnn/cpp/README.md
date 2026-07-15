# Youtu ncnn C++ Runner

[简体中文](README.zh-CN.md) | English

This directory contains the complete Youtu-VL C++ ncnn runner. The production multimodal path includes dynamic vision, image-embedding injection, dynamic prefill, and KV-cache decode.

```text
ncnn embedding -> 40-layer ncnn decoder -> ncnn final_norm -> ncnn lm_head
```

Production assets are under `../release/youtu-vl-ncnn-fp32/`. NPZ inputs, per-layer graphs, and fixed-shape vision graphs are historical parity/debug paths whose large artifacts must be regenerated through `export/` after release cleanup.

## Code layout

The runner uses conventional `.h/.cpp` modules, each compiled independently by CMake; the entry file only calls `run_app()`. Tokenizer and RunnerContext use PIMPL to hide the large vocabulary, loaded ncnn networks, and KV cache from public headers.

| File | Responsibility |
| --- | --- |
| `youtu_ncnn_decode_runner.cpp` | Shared includes, module dependency order, and entry composition |
| `youtu_runner_common.h/.cpp` | Tensor, NPY/NPZ, ncnn Mat, masks/RoPE, and error statistics |
| `youtu_tokenizer.h/.cpp` | tokenizer.json, byte-level BPE, special tokens, and text decoding |
| `youtu_model_paths.h/.cpp` | Production and historical parity model filenames |
| `youtu_vision.h/.cpp` | Image resize/patching, dynamic vision inputs, merger, and embedding injection |
| `youtu_generation.h/.cpp` | Network loading, 40-layer KV cache, prefill, and token decode |
| `youtu_cli.h/.cpp` | Argument parsing and defaults |
| `youtu_app.h/.cpp` | Top-level mode orchestration and output |

The dependency direction is `common -> tokenizer/model paths -> vision/generation -> CLI -> app -> main`. Public interfaces live in headers and implementation details remain in `.cpp` files.

## Build

The default build uses the pinned `third_party/ncnn/` Git submodule. Clone with `--recurse-submodules`, or initialize an existing checkout with:

```bash
git submodule update --init --recursive
```

Configure from either the repository root or the `cpp` subdirectory:

```bash
cmake -S youtu_vl_ncnn_port -B youtu_vl_ncnn_port/cpp/build
cmake --build youtu_vl_ncnn_port/cpp/build -j4

cmake -S youtu_vl_ncnn_port/cpp -B youtu_vl_ncnn_port/cpp/build
cmake --build youtu_vl_ncnn_port/cpp/build -j4
```

Presets are also available:

```bash
cd youtu_vl_ncnn_port
cmake --preset ncnn-source
cmake --build --preset ncnn-source
ctest --preset ncnn-source
```

To use another ncnn source tree:

```bash
cmake -S youtu_vl_ncnn_port/cpp -B youtu_vl_ncnn_port/cpp/build \
  -DNCNN_SOURCE_DIR=/path/to/ncnn
```

To use an installed ncnn CMake package:

```bash
cmake -S youtu_vl_ncnn_port/cpp -B youtu_vl_ncnn_port/cpp/build \
  -DYOUTU_USE_NCNN_SOURCE=OFF \
  -Dncnn_DIR=/path/to/ncnn/lib/cmake/ncnn \
  -DYOUTU_STB_IMAGE_INCLUDE_DIR=/path/to/ncnn/src
```

Install with:

```bash
cmake --install youtu_vl_ncnn_port/cpp/build --prefix /desired/prefix
```

## Production inference

Run directly from an image without NPZ input:

```bash
youtu_vl_ncnn_port/cpp/build/youtu_ncnn_decode_runner \
  --image youtu_vl_ncnn_port/assets/youtu_vl_test/images/coco_cats.jpg \
  --prompt "Describe this image in one sentence." \
  --full-decoder-ncnn \
  --max-new-tokens 8
```

The runner constructs the Youtu-VL image chat prefix:

```text
<|vision_start|><|image_pad|> repeated image_token_count times<|vision_end|>
```

It embeds text with ncnn, runs dynamic vision, and writes `image_embeds` into all placeholder positions. For the cat sample, preprocessing produces `384x288`, `432` patches, `108` image tokens, and `spatial_shapes=[18, 24]`.

The receipt sample exercises a different dynamic length:

```bash
youtu_vl_ncnn_port/cpp/build/youtu_ncnn_decode_runner \
  --image youtu_vl_ncnn_port/assets/youtu_vl_test/images/synthetic_receipt.png \
  --prompt "Read the visible receipt text." \
  --full-decoder-ncnn \
  --max-new-tokens 8
```

It produces `480` patches, `120` image tokens, and `image_embeds=[120, 2560]`.

Text-only inference:

```bash
youtu_vl_ncnn_port/cpp/build/youtu_ncnn_decode_runner \
  --prompt "Briefly introduce the role of ncnn in on-device AI inference." \
  --full-prefill-ncnn --full-decoder-ncnn --max-new-tokens 8
```

The dynamic prefill graph consumes the real prompt length rather than padding into `s64/s128/s256` buckets. It falls back to token-by-token decode if the dynamic prefill parameter file is unavailable.

## Tokenizer and token-ID inputs

```bash
youtu_vl_ncnn_port/cpp/build/youtu_ncnn_decode_runner \
  --prompt "Briefly introduce ncnn." --tokenize-only

youtu_vl_ncnn_port/cpp/build/youtu_ncnn_decode_runner \
  --ids 128000,12864,198 --max-new-tokens 1
```

`--tokenize-only` prints prompt IDs without loading ncnn models. Empty-cache generation starts with one masked dummy cache slot because zero-length caches are unreliable through pnnx/ncnn; the slot is removed after the first token.

## Dynamic prefill validation

```bash
youtu_vl_ncnn_port/cpp/build/youtu_ncnn_decode_runner \
  --ids 128000,198 --compare-prefill --logits-atol 2 --cache-atol 2

youtu_vl_ncnn_port/venv/bin/python \
  youtu_vl_ncnn_port/export/youtu_dynamic_prefill_smoke.py \
  --lengths 1,2,3,8,16,33 --compare-lengths 2,3
```

`--compare-prefill` compares dynamic full-prompt prefill with token-by-token full-decoder execution and reports timing, logits, next IDs, and cache differences.

## End-to-end PyTorch/ncnn parity

Text-only:

```bash
youtu_vl_ncnn_port/venv/bin/python \
  youtu_vl_ncnn_port/export/youtu_e2e_token_parity.py \
  --sample en_short --max-new-tokens 3
```

Multimodal manifest:

```bash
youtu_vl_ncnn_port/venv/bin/python \
  youtu_vl_ncnn_port/export/youtu_vl_e2e_token_parity.py \
  --only coco_cats:describe \
  --only synthetic_receipt:read_text \
  --max-new-tokens 8
```

The multimodal report checks both complete prompt IDs from the PyTorch processor versus the C++ image chat template and complete greedy generated token sequences. Failed samples record the first difference and continue unless `--fail-fast` is specified.

## Historical NPZ parity modes

Basic dump parity:

```bash
youtu_vl_ncnn_port/cpp/build/youtu_ncnn_decode_runner --steps 7
```

This reads `assets/youtu_text_test/dumps/en_short.npz` and compares per-step logits and next IDs.

Continue from a reference KV cache:

```bash
youtu_vl_ncnn_port/cpp/build/youtu_ncnn_decode_runner \
  --cache-from-npz --max-new-tokens 7
```

Bridge precomputed PyTorch image embeddings into ncnn prefill:

```bash
youtu_vl_ncnn_port/cpp/build/youtu_ncnn_decode_runner \
  --prefill-embeds-npz \
  youtu_vl_ncnn_port/assets/youtu_vl_test/vision_embeds_smoke/coco_cats_describe.npz \
  --full-decoder-ncnn --max-new-tokens 1
```

Run vision ncnn from NPZ tensors and compare intermediate output:

```bash
youtu_vl_ncnn_port/cpp/build/youtu_ncnn_decode_runner \
  --vision-npz \
  youtu_vl_ncnn_port/assets/youtu_vl_test/vision_embeds_smoke/coco_cats_describe.npz \
  --full-decoder-ncnn --max-new-tokens 1
```

The production dynamic vision path is:

```text
source image -> C++ SigLIP2 preprocessing -> C++ window/RoPE/mask
             -> dynamic SigLIP2 encoder ncnn
             -> C++ reverse-window reorder
             -> dynamic post_layernorm + merger ncnn
             -> image_embeds
```

Vision preprocessing alone can be checked against NPZ:

```bash
youtu_vl_ncnn_port/cpp/build/youtu_ncnn_decode_runner \
  --image youtu_vl_ncnn_port/assets/youtu_vl_test/images/coco_cats.jpg \
  --vision-npz \
  youtu_vl_ncnn_port/assets/youtu_vl_test/vision_embeds_smoke/coco_cats_describe.npz \
  --vision-preprocess-only --logits-atol 0.5
```

Minor JPEG pixel differences are expected between stb_image and Python/PIL. The observed normalized `pixel_values max_abs` is about `0.0157`; the complete vision embedding passes its default threshold.

`--fixed-vision-graph` is retained only for compatibility with historical local assets. The fixed-shape exporter and its large files are no longer shipped; use the dynamic vision graph for new builds. Vision inference disables fp16/bf16 storage and arithmetic because QK attention scores can overflow to NaN in the fp16 path.

## Important options

`--precision fp32|fp16` selects model weight precision. FP16 retains FP32 activations, KV cache, and arithmetic for numerical stability.

| Option | Meaning |
| --- | --- |
| `--root PATH` | Explicit repository or release root |
| `--npz FILE` | Historical reference dump |
| `--export-dir DIR` | Text ncnn model directory |
| `--steps N` | Number of parity decode steps |
| `--max-new-tokens N` | Maximum generated tokens |
| `--ids LIST` | Comma-separated token IDs |
| `--prompt TEXT` | Text prompt, normally wrapped in the Youtu-VL chat template |
| `--prefill-embeds-npz FILE` | Use `merged_inputs_embeds` as prefill input |
| `--vision-npz FILE` | Use NPZ vision inputs/reference output |
| `--image FILE` | Decode and preprocess a source image in C++ |
| `--vision-preprocess-only` | Stop after preprocessing, optionally compare with NPZ |
| `--image-patch-size N` | Patch size, default `16` |
| `--max-image-patches N` | Resize patch budget, default `512` |
| `--vision-export-dir DIR` | Dynamic vision model directory |
| `--fixed-vision-graph` | Select the historical fixed vision graph |
| `--tokenize-only` | Print prompt IDs and skip ncnn |
| `--cache-from-npz` | Initialize generation from reference KV cache |
| `--compare-prefill` | Compare dynamic prefill with token decode |
| `--threads N` | ncnn CPU thread count |
| `--logits-atol N` | Maximum permitted logits error |

## Root discovery and release layout

No machine-specific absolute paths are embedded. Root discovery order is:

1. `--root PATH`
2. `YOUTU_VL_ROOT`
3. Search upward from the runner executable
4. Search upward from the current working directory

The expected package is:

```text
release/youtu-vl-ncnn-fp32/
├── models/text/
├── models/vision/
├── tokenizer/tokenizer.json
├── ASSET_MANIFEST.json
└── README.md
```

A source-built runner discovers it automatically. For standalone distribution, place the runner under the package's `bin/` directory or point `YOUTU_VL_ROOT` to the package root.
