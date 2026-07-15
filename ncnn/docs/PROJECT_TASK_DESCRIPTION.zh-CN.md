# 项目任务说明

简体中文 | [English](PROJECT_TASK_DESCRIPTION.md)

目标是把 `tencent/Youtu-VL-4B-Instruct` 拆分并移植到 `ncnn_llm` 生态，最终用 C++ runtime 在固定输入上复现 Hugging Face/PyTorch 输出。

## 移植边界

- tokenizer 与 chat template: 复现 prompt 构造、特殊 token、byte-level BPE。
- text embed: `input_ids -> inputs_embeds`。
- decoder: `inputs_embeds + mask/RoPE/KV cache -> hidden_states + new KV cache`。
- lm_head: `hidden_states -> logits`。
- vision/image injection: 图像 encoder 输出替换 `<|image_pad|>` token 对应 embedding。

## 对齐原则

- 每个 ncnn 子网都必须能追溯到 PyTorch dump。
- 优先固定 text-only 路径，再接入图像路径。
- decoder wrapper 未稳定前，不把完整 decoder pnnx 转换当作完成标准。
