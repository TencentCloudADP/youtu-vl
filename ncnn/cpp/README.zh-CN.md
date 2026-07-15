# Youtu ncnn C++ runner

简体中文 | [English](README.md)

这个目录提供完整的 Youtu-VL C++ ncnn runner。正式图文路径包括动态 vision、image embedding 注入、动态 prefill 和 KV cache decode。

```text
ncnn embed -> 40 层 ncnn decoder -> ncnn final_norm -> ncnn lm_head
```

正式运行资产位于：

```text
../release/youtu-vl-ncnn-fp32/
```

NPZ、逐层图和 fixed vision 属于历史 parity/debug 路径，发布清理后需要通过 `export/` 脚本重新生成才能使用。

## 代码结构

runner 采用标准 `.h/.cpp` 模块，每个 `.cpp` 都由 CMake 独立编译；入口文件只负责调用 `run_app()`。Tokenizer 和 RunnerContext 使用 PIMPL 隐藏大词表、ncnn 网络和 KV cache，避免内部状态泄漏到公共头文件。

| 文件 | 职责 |
| --- | --- |
| `youtu_ncnn_decode_runner.cpp` | 公共 include、模块依赖顺序和入口组合 |
| `youtu_runner_common.h/.cpp` | Tensor、NPY/NPZ、ncnn Mat、mask/RoPE 和误差统计 |
| `youtu_tokenizer.h/.cpp` | tokenizer.json、byte-level BPE、特殊 token 和文本解码 |
| `youtu_model_paths.h/.cpp` | 正式模型与历史 parity 模型的文件名 |
| `youtu_vision.h/.cpp` | 图片 resize/patch、动态 vision 输入、merger 和 embedding 注入 |
| `youtu_generation.h/.cpp` | 网络加载、40 层 KV cache、prefill 和逐 token decode |
| `youtu_cli.h/.cpp` | 参数解析和默认值 |
| `youtu_app.h/.cpp` | 各运行模式的顶层编排和输出 |

依赖方向固定为 `common -> tokenizer/model paths -> vision/generation -> CLI -> app -> main`。公共接口放在头文件，实现细节留在 `.cpp`。

## 构建

默认使用 Git submodule 中固定版本的 ncnn 源码：

```text
youtu_vl_ncnn_port/
└── third_party/ncnn/
```

克隆仓库时使用 `git clone --recurse-submodules`；已有工作区执行 `git submodule update --init --recursive`。

直接配置和构建：

```bash
cmake -S youtu_vl_ncnn_port -B youtu_vl_ncnn_port/cpp/build
cmake --build youtu_vl_ncnn_port/cpp/build -j4
```

原有的 `cpp` 子目录入口仍然兼容：

```bash
cmake -S youtu_vl_ncnn_port/cpp -B youtu_vl_ncnn_port/cpp/build
cmake --build youtu_vl_ncnn_port/cpp/build -j4
```

也可以从项目目录使用 CMake preset：

```bash
cd youtu_vl_ncnn_port
cmake --preset ncnn-source
cmake --build --preset ncnn-source
ctest --preset ncnn-source
```

若 ncnn 不在相邻目录，显式传入源码位置：

```bash
cmake -S youtu_vl_ncnn_port/cpp -B youtu_vl_ncnn_port/cpp/build \
  -DNCNN_SOURCE_DIR=/path/to/ncnn
```

如果已有 ncnn CMake package，可以改用：

```bash
cmake -S youtu_vl_ncnn_port/cpp -B youtu_vl_ncnn_port/cpp/build -DYOUTU_USE_NCNN_SOURCE=OFF -Dncnn_DIR=/path/to/ncnn/lib/cmake/ncnn
```

系统 ncnn package 通常不安装其 `stb_image.h`，这种情况下再传入 ncnn 源码中的头文件目录：

```bash
cmake -S youtu_vl_ncnn_port/cpp -B youtu_vl_ncnn_port/cpp/build \
  -DYOUTU_USE_NCNN_SOURCE=OFF \
  -Dncnn_DIR=/path/to/ncnn/lib/cmake/ncnn \
  -DYOUTU_STB_IMAGE_INCLUDE_DIR=/path/to/ncnn/src
```

安装 runner：

```bash
cmake --install youtu_vl_ncnn_port/cpp/build --prefix /desired/prefix
```

## 运行

### Dump parity 校验

```bash
youtu_vl_ncnn_port/cpp/build/youtu_ncnn_decode_runner --steps 7
```

这会读取 `assets/youtu_text_test/dumps/en_short.npz`，对比每一步 logits / next id。

### 从已有 KV cache 继续生成

```bash
youtu_vl_ncnn_port/cpp/build/youtu_ncnn_decode_runner --cache-from-npz --max-new-tokens 7
```

这个模式不再做参考对比，而是把 dump 里的 prompt KV cache 当作初始状态，继续跑：

```text
ncnn embed -> 40 层 decoder -> final_norm -> lm_head -> argmax -> decode 文本
```

当前验证输出为：

```text
Ncnn (Neural Computing e
```

### Token ids 入口

```bash
youtu_vl_ncnn_port/cpp/build/youtu_ncnn_decode_runner --ids 128000,12864,198 --max-new-tokens 1
```

空 cache 的第一个 token 会使用一个被 mask 掉的 dummy KV slot，避开 ncnn/pnnx 对 0 长度 cache 的数值问题；第一个 token 跑完后 runner 会裁掉 dummy slot。

### 文本 prompt 入口

```bash
youtu_vl_ncnn_port/cpp/build/youtu_ncnn_decode_runner --prompt "Briefly introduce the role of ncnn in on-device AI inference." --tokenize-only
youtu_vl_ncnn_port/cpp/build/youtu_ncnn_decode_runner --prompt "Briefly introduce the role of ncnn in on-device AI inference." --full-prefill-ncnn --full-decoder-ncnn --max-new-tokens 1
```

`--tokenize-only` 用来快速检查 C++ tokenizer 的 token ids。当前样例 prompt 已对齐 Hugging Face dump 的 33 个 prompt ids。

`--full-prefill-ncnn --full-decoder-ncnn` 会使用一张 ncnn_llm 风格的动态 seq 单 decoder prefill 图：输入真实 prompt 长度，不再按 `s64/s128/s256` 这类 bucket 补零。若动态 prefill param 不存在，runner 会退回逐 token decoder 路径。

### 动态 prefill 验证

```bash
youtu_vl_ncnn_port/cpp/build/youtu_ncnn_decode_runner --ids 128000,198 --compare-prefill --logits-atol 2 --cache-atol 2
youtu_vl_ncnn_port/venv/bin/python youtu_vl_ncnn_port/export/youtu_dynamic_prefill_smoke.py --lengths 1,2,3,8,16,33 --compare-lengths 2,3
```

`--compare-prefill` 会对比两条路径：动态 seq 单 decoder prefill，以及逐 token full decoder，并打印两边耗时和 speedup。脚本用于批量检查不同 prompt 长度是否都能走 `dynamic_seq=1`，最后会汇总每个长度的动态 prefill 耗时。

### PyTorch vs ncnn 端到端 token 对齐

```bash
youtu_vl_ncnn_port/venv/bin/python youtu_vl_ncnn_port/export/youtu_e2e_token_parity.py --ids 128000,198 --max-new-tokens 1 --output-json assets/youtu_text_test/e2e_token_parity_smoke.json
youtu_vl_ncnn_port/venv/bin/python youtu_vl_ncnn_port/export/youtu_e2e_token_parity.py --sample en_short --max-new-tokens 3
```

这个脚本会先用 PyTorch/HF 原模型 greedy 生成 token ids，再调用 C++ runner 的 dynamic prefill + full decoder decode，最后逐 token 比较 `[ids] generated`。默认把 HF 生成的 prompt ids 直接传给 C++，用于排除 tokenizer/chat template 差异；需要连 C++ tokenizer 一起测时可加 `--runner-prompt`。

图文多样本完整 token 序列对齐：

```bash
youtu_vl_ncnn_port/venv/bin/python youtu_vl_ncnn_port/export/youtu_vl_e2e_token_parity.py \
  --max-new-tokens 8 \
  --output-json assets/youtu_vl_test/e2e_token_parity.json
```

默认遍历 `image_manifest.json` 的全部图文组合，模型只加载一次。可重复传入 `--only image_id:prompt_id` 选择多个样本，例如：

```bash
youtu_vl_ncnn_port/venv/bin/python youtu_vl_ncnn_port/export/youtu_vl_e2e_token_parity.py \
  --only coco_cats:describe \
  --only synthetic_receipt:read_text \
  --max-new-tokens 8
```

报告同时检查两部分：PyTorch processor 与 C++ 图像 chat 模板生成的完整 prompt ids，以及两端 greedy decode 的完整 generated ids。失败样本会记录首个差异位置并继续运行，`--fail-fast` 可改为遇到首个失败立即停止。

### 图像 embedding prefill

```bash
youtu_vl_ncnn_port/cpp/build/youtu_ncnn_decode_runner \
  --prefill-embeds-npz youtu_vl_ncnn_port/assets/youtu_vl_test/vision_embeds_smoke/coco_cats_describe.npz \
  --full-decoder-ncnn \
  --max-new-tokens 1
```

`--prefill-embeds-npz` 会读取 `merged_inputs_embeds` 和 `input_ids`，跳过 C++ token embedding，直接用 PyTorch 图像侧已注入的 LLM embeddings 做 dynamic prefill。这是接入完整 vision ncnn 前的中间桥接路径。

### Vision ncnn 图像侧入口

```bash
youtu_vl_ncnn_port/cpp/build/youtu_ncnn_decode_runner \
  --vision-npz youtu_vl_ncnn_port/assets/youtu_vl_test/vision_embeds_smoke/coco_cats_describe.npz \
  --full-decoder-ncnn \
  --max-new-tokens 1
```

`--vision-npz` 会读取 `pixel_values`、`text_inputs_embeds`、`image_token_positions` 和 `input_ids`，在 C++ 内先运行 `siglip2+merger` ncnn 图得到 `image_embeds`，再把这些图像 embedding 写回文本 embedding，最后复用 dynamic full decoder prefill。当前 smoke 样例会输出首 token `Two`，并打印 `vision.image_embeds` / `vision.merged_inputs_embeds` 的误差。

默认 vision 路径已经改成动态 patch 长度：

```text
原图 -> C++ SigLIP2 预处理 -> C++ window/RoPE/mask
     -> dynamic SigLIP2 encoder ncnn
     -> C++ reverse window reorder
     -> dynamic post_layernorm+merger ncnn
     -> image_embeds
```

正式动态 vision 图位置：

```text
release/youtu-vl-ncnn-fp32/models/vision/youtu_vl_siglip2_encoder_dynamic.ncnn.dynamic.patched.param
release/youtu-vl-ncnn-fp32/models/vision/youtu_vl_siglip2_encoder_dynamic.ncnn.bin
release/youtu-vl-ncnn-fp32/models/vision/youtu_vl_post_merger_dynamic.ncnn.dynamic.patched.param
release/youtu-vl-ncnn-fp32/models/vision/youtu_vl_post_merger_dynamic.ncnn.bin
```

如果要从原始图片开始跑并保留 NPZ 参考对比，加 `--image`：

```bash
youtu_vl_ncnn_port/cpp/build/youtu_ncnn_decode_runner \
  --vision-npz youtu_vl_ncnn_port/assets/youtu_vl_test/vision_embeds_smoke/coco_cats_describe.npz \
  --image youtu_vl_ncnn_port/assets/youtu_vl_test/images/coco_cats.jpg \
  --full-decoder-ncnn \
  --max-new-tokens 1
```

C++ 内部会完成 Youtu-VL/SigLIP2 图像预处理：图片解码、按 patch 上限 resize、抗锯齿双线性采样、归一化、2x2 merge 顺序的 patch flatten、`pixel_attention_mask`、`spatial_shapes`，以及 `image_token_count = num_patches / 4`。当前 `coco_cats.jpg` 样例会得到：

```text
input=640x480 resized=384x288 patches=432 image_tokens=108 spatial_shapes=[18, 24]
```

只检查 C++ 图像预处理时可以使用：

```bash
youtu_vl_ncnn_port/cpp/build/youtu_ncnn_decode_runner \
  --image youtu_vl_ncnn_port/assets/youtu_vl_test/images/coco_cats.jpg \
  --vision-npz youtu_vl_ncnn_port/assets/youtu_vl_test/vision_embeds_smoke/coco_cats_describe.npz \
  --vision-preprocess-only \
  --logits-atol 0.5
```

这个检查会对比 `pixel_values`、`pixel_attention_mask` 和 `spatial_shapes`。由于 C++ 使用 stb_image 解码 JPEG，和 Python/PIL 解码在个别像素上会有 1-2 个 uint8 值的细小差异；当前样例的 `pixel_values max_abs` 约为 `0.0157`，完整 vision embedding 默认阈值下通过，并生成首 token `Two`。

不依赖 `vision-npz` 的真实图文入口：

```bash
youtu_vl_ncnn_port/cpp/build/youtu_ncnn_decode_runner \
  --image youtu_vl_ncnn_port/assets/youtu_vl_test/images/coco_cats.jpg \
  --prompt "Describe this image in one sentence." \
  --full-decoder-ncnn \
  --max-new-tokens 1
```

这个模式会在 C++ 内按 Youtu-VL processor 规则构造：

```text
<|vision_start|><|image_pad|> * image_token_count <|vision_end|>
```

然后用 ncnn `embed_tokens` 生成文本 embedding，把动态 vision ncnn 得到的 `image_embeds` 写入所有 `<|image_pad|>` 位置。当前 `coco_cats.jpg` 首 token 为 `Two`。另一个非 432 patch 的样例也已跑通：

```bash
youtu_vl_ncnn_port/cpp/build/youtu_ncnn_decode_runner \
  --image youtu_vl_ncnn_port/assets/youtu_vl_test/images/synthetic_receipt.png \
  --prompt "Read the visible receipt text." \
  --full-decoder-ncnn \
  --max-new-tokens 1
```

该图预处理结果是 `patches=480 image_tokens=120`，动态 vision 输出 `image_embeds=[120, 2560]`。

runner 仍保留 `--fixed-vision-graph`，仅用于兼容已有的历史本地资产。固定长度导出器和大文件已经停止维护；新的构建应统一使用动态 vision 图。历史文件名为：

```text
assets/youtu_vl_export/youtu_vl_siglip2_merger_fixed_mmperm_mask1e4.ncnn.param
assets/youtu_vl_export/youtu_vl_siglip2_merger_fixed_mmperm_mask1e4.ncnn.bin
```

vision 图强制关闭 ncnn fp16/bf16 存储和算术，避免视觉 attention 的 QK 分数在 fp16 路径上溢出成 NaN。

常用参数：

- `--precision fp32|fp16`：选择模型权重精度；FP16 仍使用 FP32 激活、KV cache 和算术，以优先保证数值稳定

- `--root PATH`：显式指定项目根目录
- `--npz FILE`：测试 dump
- `--export-dir DIR`：ncnn param/bin 所在目录
- `--steps N`：连续 decode 步数
- `--max-new-tokens N`：生成模式的新 token 数
- `--ids LIST`：逗号分隔 token ids
- `--prompt TEXT`：文本 prompt，默认套 Youtu-VL chat 模板
- `--prefill-embeds-npz FILE`：读取 `merged_inputs_embeds` 作为 prefill 输入，用于图像 embedding 桥接
- `--vision-npz FILE`：读取图像侧 NPZ，在 C++ 内运行 vision ncnn 并注入 image embeddings
- `--image FILE`：读取原始图片，在 C++ 内生成 SigLIP2 `pixel_values` / mask / `spatial_shapes`
- `--vision-preprocess-only`：只运行 C++ 图像预处理，可配合 `--vision-npz` 做参考对比
- `--image-patch-size N`：图像 patch size，默认 `16`
- `--max-image-patches N`：resize 后最大 patch 数，默认 `512`
- `--vision-export-dir DIR`：显式指定 vision ncnn param/bin 目录；默认自动使用发布包 `models/vision`
- `--vision-stem NAME`：vision ncnn 文件名前缀，默认 `youtu_vl_siglip2_merger_fixed_mmperm_mask1e4`
- `--vision-encoder-stem NAME`：动态 vision encoder 文件名前缀，默认 `youtu_vl_siglip2_encoder_dynamic`
- `--vision-post-merger-stem NAME`：动态 post_layernorm+merger 文件名前缀，默认 `youtu_vl_post_merger_dynamic`
- `--fixed-vision-graph`：使用旧 fixed `siglip2+merger` 图
- `--tokenize-only`：只输出 prompt token ids，不跑 ncnn
- `--cache-from-npz`：使用 dump 中已有 KV cache 作为生成初始状态
- `--compare-prefill`：对比动态 prefill 和逐 token full decoder 的 logits / next id / KV cache
- `--threads N`：ncnn CPU 线程数
- `--logits-atol N`：logits 最大误差阈值

runner 不再包含本机绝对路径。项目根目录按以下优先级确定：

1. `--root PATH`
2. 环境变量 `YOUTU_VL_ROOT`
3. 从 runner 可执行文件所在目录逐级向上查找
4. 从当前工作目录逐级向上查找

源码构建目录中的 runner 因此可以直接运行；安装到独立目录后，建议设置 `YOUTU_VL_ROOT` 或传入 `--root`。

## 发布资产布局

正式运行资产位于：

```text
release/youtu-vl-ncnn-fp32/
├── models/text/
├── models/vision/
├── tokenizer/tokenizer.json
├── ASSET_MANIFEST.json
└── README.zh-CN.md
```

源码目录中的 runner 会自动发现该发布包。独立分发时，也可以把 runner 放到发布包的 `bin/`，或通过 `YOUTU_VL_ROOT` 指向发布包根目录。
