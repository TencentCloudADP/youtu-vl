# ncnn_llm Architecture Notes

[简体中文](NCNN_LLM_CODEBASE_REPORT.zh-CN.md) | English

These notes are based on a historical snapshot of `https://github.com/futz12/ncnn_llm`. The project is used only as an architecture reference and is not part of this repository's default build.

- `src/ncnn_text_runtime.*` provides general text-runtime helpers for embedding, decoder execution with KV cache, lm_head, and sampling.
- The decoder runtime expects input names `in0` for embeddings, `in1` for the mask, `in2` for the cosine cache, and `in3` for the sine cache. KV tensors are named `cache_k{i}` / `cache_v{i}` and `out_cache_k{i}` / `out_cache_v{i}`.
- `examples/bytelevelbpe_main.cpp` demonstrates `BpeTokenizer::LoadFromFiles(vocab, merges, SpecialTokensConfig, ...)`.
- The current Youtu-VL runner loads Hugging Face `tokenizer.json` directly; tokenizer-probe JSON files verify prompt and token-ID parity.

## Implications for Youtu-VL

- The decoder wrapper in `youtu_vl_export.py` should follow the `ncnn_text_runtime` input/output naming convention where practical.
- Youtu-VL special tokens must include at least `<|begin_of_text|>`, `<|end_of_text|>`, `<|vision_start|>`, `<|vision_end|>`, `<|image_pad|>`, and `<|video_pad|>`.
- The key C++ operation for the image path is not tokenization itself, but replacing `<|image_pad|>` positions with vision embeddings.
