# Youtu-VL 图文测试资产

简体中文 | [English](README.md)

本目录用于 P0/P1 图文入口基线。`image_manifest.json` 与现有 `assets/youtu_tokenizer_probe/*.json` 的样本命名保持一致。

## 目录内容

- `image_manifest.json`: 图片、prompt 与模型路径配置。
- `images/`: 本地测试图片。当前快照未包含图片，需要手动放入或在 manifest 中补 URL。
- `dumps/`: `export/youtu_vl_reference.py` 生成的 PyTorch 参考 dump。

## 生成 tokenizer probe

```bash
python3 export/youtu_vl_tokenizer_probe.py \
  --manifest assets/youtu_vl_test/image_manifest.json \
  --output-dir assets/youtu_tokenizer_probe
```

## 生成 P0 图文 dump

```bash
python3 export/youtu_vl_reference.py \
  --manifest assets/youtu_vl_test/image_manifest.json \
  --output-dir assets/youtu_vl_test/dumps \
  --only coco_cats:describe \
  --max-new-tokens 8
```

## 图文端到端对齐

完成 C++ runner 构建并放好 FP32 runtime 资产后，直接比较完整 processor prompt 和生成 token 序列：

```bash
venv/bin/python export/youtu_vl_e2e_token_parity.py \
  --only coco_cats:describe \
  --only coco_cats:count \
  --only synthetic_receipt:read_text \
  --max-new-tokens 8
```
