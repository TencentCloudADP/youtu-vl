# 已完成任务记录

简体中文 | [English](COMPLETED_TASKS.md)

## 当前已完成

- PyTorch text/VL 参考 dump、tokenizer probe 和端到端 token parity 脚本。
- pnnx 转换后的 embed、动态 40 层 decoder、final norm、lm_head。
- 动态 patch 长度 SigLIP2 encoder 与 post-merger ncnn 图。
- C++ tokenizer、图像预处理、image embedding 注入、prefill、KV cache decode 和文本解码。
- 不依赖 NPZ 的原图到文本 C++ 推理。
- 代表图像描述、计数、OCR 样本的连续 token 对齐。
- 无本机硬编码路径的 CMake、presets、安装目标和 CTest smoke。
- 约 20GB 的最小 FP32 发布运行集及 SHA-256 manifest。
- ncnn 固定版本 Git submodule 和 Linux/Windows 编译 workflow。

## 仍待完成

- manifest 全部图文样本的长序列/EOS 一致性报告。
- Linux 和 Windows 上携带完整模型的真实推理验证。
- GitHub Release 模型上传与下载 URL。
- GitHub Discussion 技术总结。
- 完成 FP16 发布验证与可选的 ncnn_llm Pull Request。
