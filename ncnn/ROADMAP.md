# Youtu-VL ncnn Porting Roadmap

[简体中文](ROADMAP.zh-CN.md) | English

## Current status

- The P0-P4 core path is complete: tokenizer, embedding, dynamic vision, merger, dynamic 40-layer decoder, KV cache, final norm, and lm_head are integrated into the C++ runner.
- Image-to-text inference no longer depends on NPZ files. Dynamic image patch lengths and dynamic text sequence lengths are operational.
- The minimum FP32 runtime set is organized under `release/youtu-vl-ncnn-fp32/`; export intermediates have been removed.
- Representative multimodal samples have passed multi-token PyTorch/ncnn parity tests.

## Remaining work

1. Complete long-sequence and EOS token parity for every manifest sample.
2. Verify both CMake builds and real model inference on Linux and Windows.
3. Add release download instructions and a fully reproducible export workflow.
4. Complete FP16 release packaging and end-to-end token-parity validation.
5. Publish the GitHub repository and a technical-summary Discussion.

The remaining P5 acceptance work primarily concerns cross-platform execution and complete final-text parity.
