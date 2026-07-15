# Export Scripts

[简体中文](README.zh-CN.md) | English

This directory retains the current FP32/FP16 export workflow, end-to-end verification, and diagnostics still reused by production exporters. Regular users only need the C++ runner and do not need these Python scripts.

## Public workflow

| Script | Purpose |
| --- | --- |
| `youtu_text_reference.py` | Generate text PyTorch reference NPZ files and metadata |
| `youtu_vl_reference.py` | Generate multimodal PyTorch reference NPZ files and metadata |
| `youtu_vl_tokenizer_probe.py` | Record processor/tokenizer prompts and token IDs independently |
| `youtu_vl_vision_embed_probe.py` | Record vision, merger, and embedding-injection boundaries |
| `youtu_vl_export.py` | Export `embed_tokens` and `lm_head` |
| `youtu_full_decoder_probe.py` | Export the single 40-layer decode or dynamic-prefill graph |
| `youtu_final_norm_probe.py` | Export the final RMSNorm |
| `youtu_vl_vision_dynamic_export.py` | Export the dynamic SigLIP2 encoder and post-merger |
| `patch_ncnn_param.py` | Adapt pnnx params into dynamic graphs required by the ncnn runtime |
| `youtu_e2e_token_parity.py` | Compare complete text token sequences between PyTorch and C++ ncnn |
| `youtu_vl_e2e_token_parity.py` | Compare complete multimodal token sequences across several samples |
| `youtu_dynamic_prefill_smoke.py` | Validate multiple prompt lengths and prefill numerics |

## Validation and diagnostics

| Script | Scope |
| --- | --- |
| `youtu_ncnn_embed_parity.py` | embedding |
| `youtu_ncnn_lm_head_parity.py` | lm_head logits and top-k |
| `youtu_ncnn_decoder_layer_parity.py` | one decoder layer |
| `youtu_ncnn_decoder_stack_parity.py` | accumulated error across 40 layer graphs |
| `youtu_ncnn_decoder_parity.py` | decoder-step dump |
| `youtu_ncnn_full_decoder_parity.py` | single 40-layer decode graph |
| `youtu_ncnn_prefill_parity.py` | dynamic prefill output and KV cache |
| `youtu_decoder_wrapper_probe.py` | flattened PyTorch decoder boundary |
| `youtu_decoder_layer_probe.py` | minimal layer export and diagnosis |

Production exporters reuse some model-loading and tensor helpers from these scripts, so they are not primary entry points but must remain available.

`_youtu_vision_export_utils.py` is a private support module and should not be run directly.

## Minimal export order

Large TorchScript, ONNX, and pnnx intermediates are not stored in Git. Restore the Hugging Face weights, install the project venv, and generate reference NPZ files first.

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

Production exporters use the unified `--precision fp32|fp16` option. FP16 output defaults to `assets/youtu_text_export/fp16/` and `assets/youtu_vl_export/fp16/`, leaving FP32 artifacts untouched. Decoder conversion can reuse an existing trace:

```bash
venv/bin/python export/youtu_full_decoder_probe.py \
  --mode decode --precision fp16 --run-pnnx --patch-param \
  --torchscript assets/youtu_text_export/youtu_decoder_full_manual_kv_sdpa_ncnn.pt \
  --pnnx venv/bin/pnnx
```

The supported reduced-size path is FP16 weight storage with FP32 activations, KV cache, and arithmetic. See [`../docs/TECHNICAL_REPORT.md`](../docs/TECHNICAL_REPORT.md) for model preparation and release-tree assembly.
