# export 脚本说明

简体中文 | [English](README.md)

这里仅保留当前 FP32/FP16 导出流程、端到端验证，以及仍被正式导出器复用的诊断工具。普通使用者只需运行 C++ runner，不需要执行这些 Python 脚本。

## 正式工作流

| 脚本 | 用途 |
| --- | --- |
| `youtu_text_reference.py` | 生成文本 PyTorch reference NPZ 和 metadata |
| `youtu_vl_reference.py` | 生成图文 PyTorch reference NPZ 和 metadata |
| `youtu_vl_tokenizer_probe.py` | 单独记录 processor/tokenizer 的 prompt 与 token IDs |
| `youtu_vl_vision_embed_probe.py` | 记录 vision、merger 和 embedding 注入边界 |
| `youtu_vl_export.py` | 导出 `embed_tokens` 和 `lm_head` |
| `youtu_full_decoder_probe.py` | 导出单个 40 层 decode 或动态 prefill 图 |
| `youtu_final_norm_probe.py` | 导出 final RMSNorm |
| `youtu_vl_vision_dynamic_export.py` | 导出动态 SigLIP2 encoder 和 post-merger |
| `patch_ncnn_param.py` | 把 pnnx param 调整为 ncnn runtime 所需的动态图 |
| `youtu_e2e_token_parity.py` | 文本 PyTorch 与 C++ ncnn 完整 token 对齐 |
| `youtu_vl_e2e_token_parity.py` | 多样本图文 PyTorch 与 C++ ncnn 完整 token 对齐 |
| `youtu_dynamic_prefill_smoke.py` | 验证多个 prompt 长度和 prefill 数值 |

## 验收与诊断工具

| 脚本 | 检查范围 |
| --- | --- |
| `youtu_ncnn_embed_parity.py` | embedding |
| `youtu_ncnn_lm_head_parity.py` | lm_head logits 和 top-k |
| `youtu_ncnn_decoder_layer_parity.py` | 单个 decoder layer |
| `youtu_ncnn_decoder_stack_parity.py` | 40 个逐层图的累计误差 |
| `youtu_ncnn_decoder_parity.py` | decoder step dump |
| `youtu_ncnn_full_decoder_parity.py` | 单个 40 层 decode 大图 |
| `youtu_ncnn_prefill_parity.py` | 动态 prefill 输出和 KV cache |
| `youtu_decoder_wrapper_probe.py` | PyTorch flattened decoder 边界 |
| `youtu_decoder_layer_probe.py` | 最小单层导出与定位 |

正式导出器仍复用其中一部分模型加载和张量辅助函数，因此它们不是主要入口，但不能随意删除。

以下划线开头的 `_youtu_vision_export_utils.py` 是内部模块，不应直接运行。

## 最小导出顺序

大型 TorchScript、ONNX 和 pnnx 中间文件不保存在 Git 仓库中。开始前需要恢复 Hugging Face 权重、安装项目 venv，并生成 reference NPZ。

```bash
venv/bin/python export/youtu_text_reference.py --only en_short --dtype fp32

venv/bin/python export/youtu_vl_export.py \
  --target embed_tokens --trace --run-pnnx --pnnx venv/bin/pnnx

venv/bin/python export/youtu_final_norm_probe.py \
  --trace --run-pnnx --pnnx venv/bin/pnnx

venv/bin/python export/youtu_full_decoder_probe.py \
  --mode decode --trace --run-pnnx --patch-param --pnnx venv/bin/pnnx

venv/bin/python export/youtu_full_decoder_probe.py \
  --mode prefill --trace --run-pnnx --patch-param --pnnx venv/bin/pnnx

venv/bin/python export/youtu_vl_vision_dynamic_export.py \
  --input-npz assets/youtu_vl_test/vision_embeds_smoke/coco_cats_describe.npz \
  --trace --run-pnnx --patch-param --pnnx venv/bin/pnnx
```

正式导出器统一使用 `--precision fp32|fp16`。FP16 产物默认写入 `assets/youtu_text_export/fp16/` 和 `assets/youtu_vl_export/fp16/`，不会覆盖 FP32。decoder 可以复用已有 trace：

```bash
venv/bin/python export/youtu_full_decoder_probe.py \
  --mode decode --precision fp16 --run-pnnx --patch-param \
  --torchscript assets/youtu_text_export/youtu_decoder_full_manual_kv_sdpa_ncnn.pt \
  --pnnx venv/bin/pnnx
```

当前支持的减小体积方案是 FP16 权重存储，并保留 FP32 激活、KV cache 和算术；完整的模型准备和发布目录装配方法见 [`../docs/TECHNICAL_REPORT.zh-CN.md`](../docs/TECHNICAL_REPORT.zh-CN.md)。
