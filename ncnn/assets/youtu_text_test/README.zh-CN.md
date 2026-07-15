# Youtu-VL Text-Only 测试资产

简体中文 | [English](README.md)

本目录存放 P2 文本子路径的固定输入与 PyTorch dump。

## 目录内容

- `text_manifest.json`: 文本样本清单，默认指向 `assets/hf/Youtu-VL-4B-Instruct`。
- `dumps/`: `export/youtu_text_reference.py` 生成的 `.npz` 与 `metadata.json`。

## 生成 P2B dump

先准备本地 HF 模型目录：

```bash
cd youtu_vl_ncnn_port
python3 -m pip install -r requirements.txt
huggingface-cli download tencent/Youtu-VL-4B-Instruct --local-dir assets/hf/Youtu-VL-4B-Instruct
```

生成文本参考 dump：

```bash
python3 export/youtu_text_reference.py \
  --manifest assets/youtu_text_test/text_manifest.json \
  --output-dir assets/youtu_text_test/dumps \
  --only en_short \
  --max-new-tokens 8
```

随后使用 `export/youtu_vl_export.py` 准备 P2D TorchScript / pnnx 产物。
