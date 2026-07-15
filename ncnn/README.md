# Youtu-VL ncnn Port

[简体中文](README.zh-CN.md) | English

This project ports `TencentCloudADP/youtu-vl` / `tencent/Youtu-VL-4B-Instruct` to the `ncnn_llm` ecosystem. It is an independent experimental project and does not modify the upstream `ncnn_llm` source tree.

The final goal is to convert Youtu-VL to ncnn with `pnnx`, implement a low-dependency C++ runtime based on ideas from (or a fork of) `ncnn_llm`, and use CMake to support at least Linux and Windows. Given the same input, the final text produced by ncnn must match the original PyTorch implementation.

## Project layout

- `third_party/ncnn/`: pinned ncnn Git submodule required for source builds.
- `ncnn_llm`: architecture reference only; it is not part of the default build.
- `export/`: Hugging Face/PyTorch references, pnnx export tools, and parity tests.
- `assets/youtu_vl_test/`: P0 test images, manifests, and reference dumps.
- `docs/`: architecture analysis, implementation reports, and porting notes.

## Current status

The FP32 text and vision networks have been converted to ncnn, and FP16 weight-storage export is supported as the reduced-size path. The C++ runtime can run the complete path from a source image to generated text:

```text
image -> C++ SigLIP2 preprocessing -> dynamic vision ncnn -> merger
      -> image embedding injection -> dynamic 40-layer decoder prefill
      -> KV-cache decode -> final norm -> lm_head -> text
```

The minimum runtime asset set is organized under `release/youtu-vl-ncnn-fp32/`. PyTorch, ONNX, pnnx intermediates, layer-level debug graphs, and the original Hugging Face weights are intentionally excluded and can be regenerated with the export scripts.

## Build and run

```bash
git clone --recurse-submodules https://github.com/AtomAlpaca/Youtu-VL-ncnn.git
cd Youtu-VL-ncnn

cmake --preset ncnn-source
cmake --build --preset ncnn-source

cpp/build-release/cpp/youtu_ncnn_decode_runner \
  --image assets/youtu_vl_test/images/coco_cats.jpg \
  --prompt "Describe this image in one sentence." \
  --full-decoder-ncnn \
  --max-new-tokens 8
```

See `release/youtu-vl-ncnn-fp32/ASSET_MANIFEST.json` for asset paths, SHA-256 hashes, and hard-link relationships.

FP16 weights can be generated with exporter option `--precision fp16` and selected with runner option `--precision fp16`. The current implementation keeps activations, KV cache, and arithmetic in FP32 for numerical stability; complete FP16 assets belong in a separate release directory.

Model `.bin` files and the tokenizer are not committed to Git. After obtaining the release assets, the following paths must exist:

```text
release/youtu-vl-ncnn-fp32/models/text/
release/youtu-vl-ncnn-fp32/models/vision/
release/youtu-vl-ncnn-fp32/tokenizer/tokenizer.json
```

`ncnn_llm` is not a build dependency. Clone it separately when comparing its implementation:

```bash
git clone https://github.com/futz12/ncnn_llm.git ../ncnn_llm
```

## Verification status

- Real multimodal inference has been verified on macOS ARM64.
- Linux and Windows workflows compile without model assets and run a `--help` smoke test.
- The complete FP32 model is about 20 GB and must be distributed through GitHub Releases or another large-file host.
- Long-sequence/EOS parity across every multimodal sample and real model inference on Linux and Windows remain to be completed.

## Documentation

- [Technical report](docs/TECHNICAL_REPORT.md): beginner-oriented architecture, implementation history, file index, and usage guide.
- [Documentation index](docs/README.md): choose the right document for building, exporting, validating, or contributing.
- [Export scripts](export/README.md): production export order and diagnostic script index.
- [C++ runner](cpp/README.md): runtime options, build layouts, and parity commands.
- [Completed work](docs/COMPLETED_TASKS.md)
- [Task description](docs/PROJECT_TASK_DESCRIPTION.md)
- [Roadmap](ROADMAP.md)
- [Text test assets](assets/youtu_text_test/README.md)
- [Vision-language test assets](assets/youtu_vl_test/README.md)
- [ncnn_llm codebase notes](docs/NCNN_LLM_CODEBASE_REPORT.md)
