# Completed Work

[简体中文](COMPLETED_TASKS.zh-CN.md) | English

## Completed

- PyTorch text/VL reference dumps, tokenizer probes, and end-to-end token-parity scripts.
- pnnx-converted embedding, dynamic 40-layer decoder, final norm, and lm_head.
- Dynamic-patch SigLIP2 encoder and post-merger ncnn graphs.
- C++ tokenizer, image preprocessing, image embedding injection, prefill, KV-cache decode, and text decoding.
- Source-image-to-text C++ inference without NPZ dependencies.
- Consecutive-token parity on representative description, counting, and OCR samples.
- CMake configuration without machine-specific paths, presets, install target, and CTest smoke test.
- A minimum FP32 runtime package of approximately 20 GB with a SHA-256 manifest.
- A pinned ncnn Git submodule and Linux/Windows compilation workflows.

## Remaining

- Long-sequence/EOS parity report covering every multimodal manifest sample.
- Real inference with the complete model on Linux and Windows.
- GitHub Release upload and model download URL.
- GitHub Discussion technical summary.
- Complete FP16 release validation and an optional `ncnn_llm` pull request.
