# ncnn_llm 参考结构简报

简体中文 | [English](NCNN_LLM_CODEBASE_REPORT.md)

基于 `https://github.com/futz12/ncnn_llm` 的历史代码快照阅读；该项目仅作架构参考，不参与本仓库默认构建：

- `src/ncnn_text_runtime.*` 已有通用文本 runtime 辅助函数：embed、decoder with KV、lm_head、采样。
- decoder runtime 约定输入名为 `in0` embeds、`in1` mask、`in2` cos cache、`in3` sin cache，KV cache 名称为 `cache_k{i}` / `cache_v{i}` 与 `out_cache_k{i}` / `out_cache_v{i}`。
- `examples/bytelevelbpe_main.cpp` 展示了 `BpeTokenizer::LoadFromFiles(vocab, merges, SpecialTokensConfig, ...)` 的使用方式。
- 当前 Youtu-VL runner 直接读取 Hugging Face `tokenizer.json`，并使用 tokenizer probe JSON 验证 prompt 和 token IDs 对齐。

## 对 Youtu-VL 的影响

- `youtu_vl_export.py` 的 decoder wrapper 应尽量贴近 `ncnn_text_runtime` 的输入/输出命名。
- Youtu-VL 特殊 token 至少需要覆盖 `<|begin_of_text|>`、`<|end_of_text|>`、`<|vision_start|>`、`<|vision_end|>`、`<|image_pad|>`、`<|video_pad|>`。
- 图像路径的关键 C++ 逻辑不是 tokenizer 本身，而是把 `<|image_pad|>` 位置替换为视觉 embedding。
