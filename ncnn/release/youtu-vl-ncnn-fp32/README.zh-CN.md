# Youtu-VL ncnn FP32 运行资产

简体中文 | [English](README.md)

这是 C++ runner 所需的最小动态图运行集，不包含 PyTorch、ONNX、pnnx 中间文件、逐层调试图或测试 dump。

目录结构：

```text
models/text/       embed、动态 prefill、动态 decode、final norm、lm_head
models/vision/     动态 SigLIP2 encoder 和 post-merger
tokenizer/         Hugging Face tokenizer.json
licenses/          上游模型许可证
ASSET_MANIFEST.json
```

从源码构建目录运行时会自动发现本目录：

```bash
cpp/build/youtu_ncnn_decode_runner \
  --image assets/youtu_vl_test/images/coco_cats.jpg \
  --prompt "Describe this image in one sentence." \
  --full-decoder-ncnn \
  --max-new-tokens 8
```

独立安装 runner 后，设置发布包位置：

```bash
YOUTU_VL_ROOT=/path/to/youtu-vl-ncnn-fp32 \
  youtu_ncnn_decode_runner --image image.jpg --prompt "Describe this image." \
  --full-decoder-ncnn --max-new-tokens 8
```

注意：当前是 FP32 验证资产，体积仍然很大。decode 与 prefill 的权重内容完全相同，在本地目录中使用硬链接共享物理存储；制作归档时应使用保留硬链接的工具。
