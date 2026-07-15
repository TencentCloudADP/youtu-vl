# Youtu-VL ncnn 移植路线图

简体中文 | [English](ROADMAP.md)

## 当前状态

- P0-P4 核心链路已经完成：tokenizer、embed、动态 vision、merger、动态 40 层 decoder、KV cache、final norm 和 lm_head 均已接入 C++ runner。
- 原图到文本不再依赖 NPZ，动态图片 patch 长度和动态文本 seq 长度已经跑通。
- FP32 最小运行集已整理到 `release/youtu-vl-ncnn-fp32/`，中间导出资产已清理。
- 代表图文样本已完成多 token PyTorch/ncnn 对齐。

## 当前待办

1. 跑完 manifest 全部样本的长序列/EOS token 对齐。
2. 在 Linux 和 Windows 上完成 CMake 编译及真实推理验证。
3. 增加 CI、发布下载说明和可复现导出流程。
4. 完成 FP16 发布包与端到端 token 对齐验证。
5. 发布 GitHub repo 与技术总结 Discussion。

P5 的剩余验收重点是跨平台和全量最终文本一致性。
