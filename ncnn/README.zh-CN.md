# Youtu-VL ncnn 移植实验项目

简体中文 | [English](README.md)

本项目用于把 `TencentCloudADP/youtu-vl` / `tencent/Youtu-VL-4B-Instruct` 移植到 `ncnn_llm` 生态。它是一个独立实验项目，不直接修改上游 `ncnn_llm` 源码。

最终交付目标是使用 `pnnx` 将 Youtu-VL 转换到 ncnn，参考或 fork `ncnn_llm` 实现尽量少第三方依赖的 C++ runtime，并用 CMake 保证至少 Linux 与 Windows 两个平台可编译运行。在相同输入下，ncnn 版本输出的最终文本需要与 PyTorch 原版一致。

## 项目关系

- `third_party/ncnn/`: 构建所需的固定版本 ncnn submodule。
- `ncnn_llm`: 仅作为架构参考，不参与默认构建，按需单独 clone。
- `./export/`: HF/PyTorch 参考、pnnx 导出和 parity 脚本。
- `./assets/youtu_vl_test/`: P0 测试图片、manifest 和 dump。
- `./docs/`: 对 `ncnn_llm` 的结构分析和移植参考文档。

## 当前阶段

当前已经完成 FP32 文本与图像侧 ncnn 转换，并支持以 FP16 权重存储作为减小体积的发布路径。C++ 已具备从原图到最终文本的完整推理链路：

```text
原图 -> C++ SigLIP2 预处理 -> 动态 vision ncnn -> merger
     -> image embedding 注入 -> 动态 40 层 decoder prefill
     -> KV cache decode -> final_norm -> lm_head -> 文本
```

最小运行资产整理在 `release/youtu-vl-ncnn-fp32/`。PyTorch、ONNX、pnnx 中间文件、逐层调试图和原始 HF 权重不进入发布目录，需要时可通过导出脚本重新生成。

## 构建与运行

```bash
git clone --recurse-submodules https://github.com/AtomAlpaca/Youtu-VL-ncnn.git
cd Youtu-VL-ncnn

cmake --preset ncnn-source
cmake --build --preset ncnn-source

cpp/build-release/cpp/youtu_ncnn_decode_runner \
  --image assets/youtu_vl_test/images/coco_cats.jpg \
  --prompt "Describe this image in one sentence." \
  --full-decoder-ncnn \
  --max-new-tokens 8
```

发布资产清单、SHA-256 和硬链接关系见 `release/youtu-vl-ncnn-fp32/ASSET_MANIFEST.json`。

FP16 权重可通过导出脚本的 `--precision fp16` 生成，并使用 runner 的 `--precision fp16` 选择。当前实现保留 FP32 激活、KV cache 和算术，优先保证数值稳定；完整 FP16 资产应放入独立发布目录。

模型 `.bin` 和 tokenizer 不提交到 Git。下载发布资产后，应保持以下目录存在：

```text
release/youtu-vl-ncnn-fp32/models/text/
release/youtu-vl-ncnn-fp32/models/vision/
release/youtu-vl-ncnn-fp32/tokenizer/tokenizer.json
```

`ncnn_llm` 不是构建依赖。如需对照其实现：

```bash
git clone https://github.com/futz12/ncnn_llm.git ../ncnn_llm
```

## 仓库状态

- macOS ARM64 已完成真实图文推理验证。
- Linux/Windows workflow 负责无模型 CMake 编译与 `--help` smoke。
- 完整 FP32 模型约 20GB，通过 GitHub Release 或其他大文件存储分发。
- 尚待完成全部图文样本的长序列/EOS 对齐，以及 Linux/Windows 真机模型推理。

## 推荐阅读

- [docs/TECHNICAL_REPORT.zh-CN.md](docs/TECHNICAL_REPORT.zh-CN.md)：面向初学者的完整技术报告、实现过程、文件索引和使用方法。
- [docs/README.zh-CN.md](docs/README.zh-CN.md)：按构建、导出、验证、贡献等目的选择文档。
- [export/README.zh-CN.md](export/README.zh-CN.md)：正式导出顺序与诊断脚本索引。
- [cpp/README.zh-CN.md](cpp/README.zh-CN.md)：runner 参数、构建目录和对齐命令。
- [docs/COMPLETED_TASKS.zh-CN.md](docs/COMPLETED_TASKS.zh-CN.md)
- [docs/PROJECT_TASK_DESCRIPTION.zh-CN.md](docs/PROJECT_TASK_DESCRIPTION.zh-CN.md)
- [ROADMAP.zh-CN.md](ROADMAP.zh-CN.md)
- [assets/youtu_text_test/README.zh-CN.md](assets/youtu_text_test/README.zh-CN.md)
- [assets/youtu_vl_test/README.zh-CN.md](assets/youtu_vl_test/README.zh-CN.md)
- [docs/NCNN_LLM_CODEBASE_REPORT.zh-CN.md](docs/NCNN_LLM_CODEBASE_REPORT.zh-CN.md)
