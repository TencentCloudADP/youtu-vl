# Project Task Description

[简体中文](PROJECT_TASK_DESCRIPTION.zh-CN.md) | English

The goal is to split and port `tencent/Youtu-VL-4B-Instruct` into the `ncnn_llm` ecosystem, then reproduce Hugging Face/PyTorch output for fixed inputs with a C++ runtime.

## Porting boundaries

- Tokenizer and chat template: reproduce prompt construction, special tokens, and byte-level BPE.
- Text embedding: `input_ids -> inputs_embeds`.
- Decoder: `inputs_embeds + mask/RoPE/KV cache -> hidden_states + new KV cache`.
- lm_head: `hidden_states -> logits`.
- Vision/image injection: replace embeddings at `<|image_pad|>` token positions with vision encoder output.

## Parity principles

- Every ncnn subnetwork must be traceable to a PyTorch reference dump.
- Stabilize the text-only path before integrating the vision path.
- A complete decoder pnnx conversion is not considered finished until the decoder wrapper is stable.
