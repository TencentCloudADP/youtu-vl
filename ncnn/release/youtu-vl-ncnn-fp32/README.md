# Youtu-VL ncnn FP32 Runtime Assets

[简体中文](README.zh-CN.md) | English

This is the minimum dynamic-graph runtime set required by the C++ runner. It excludes PyTorch, ONNX, pnnx intermediates, per-layer debug graphs, and test dumps.

```text
models/text/       embedding, dynamic prefill/decode, final norm, and lm_head
models/vision/     dynamic SigLIP2 encoder and post-merger
tokenizer/         Hugging Face tokenizer.json
licenses/          upstream model licenses
ASSET_MANIFEST.json
```

The runner automatically discovers this directory when launched from a source build:

```bash
cpp/build/youtu_ncnn_decode_runner \
  --image assets/youtu_vl_test/images/coco_cats.jpg \
  --prompt "Describe this image in one sentence." \
  --full-decoder-ncnn \
  --max-new-tokens 8
```

For a separately installed runner, set the release package location:

```bash
YOUTU_VL_ROOT=/path/to/youtu-vl-ncnn-fp32 \
  youtu_ncnn_decode_runner --image image.jpg --prompt "Describe this image." \
  --full-decoder-ncnn --max-new-tokens 8
```

This is an FP32 validation package and remains large. Decode and prefill use identical weight data and are hard-linked locally to share physical storage. Use an archive format and tool that preserve hard links when packaging it.
