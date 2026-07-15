# Youtu-VL ncnn 移植技术报告

简体中文 | [English](TECHNICAL_REPORT.md)

> 面向第一次接触大模型、视觉语言模型、pnnx 和 ncnn 的读者。
>
> 仓库：<https://github.com/AtomAlpaca/Youtu-VL-ncnn>

## TL;DR

下面的最短路径假设你已经取得 FP32 运行资产。它会从源码构建 C++ runner，再对一张图片执行端到端推理；不需要 Python、PyTorch 或 Transformers。

前置条件：CMake、C++17 编译器、zlib，以及约 20GB 磁盘空间存放运行资产。

```bash
git clone --recurse-submodules https://github.com/AtomAlpaca/Youtu-VL-ncnn.git
cd Youtu-VL-ncnn

cmake --preset ncnn-source
cmake --build --preset ncnn-source --parallel 4

cpp/build-release/cpp/youtu_ncnn_decode_runner \
  --image assets/youtu_vl_test/images/coco_cats.jpg \
  --prompt "Describe this image in one sentence." \
  --full-decoder-ncnn \
  --max-new-tokens 8
```

运行前，以下文件必须存在；模型 `.bin` 和 tokenizer 很大，故不随 Git 仓库提交：

```text
release/youtu-vl-ncnn-fp32/models/text/
release/youtu-vl-ncnn-fp32/models/vision/
release/youtu-vl-ncnn-fp32/tokenizer/tokenizer.json
```

如果 runner 和发布资产不在同一仓库目录，增加 `--root /path/to/youtu-vl-ncnn-fp32`，或设置 `YOUTU_VL_ROOT=/path/to/youtu-vl-ncnn-fp32`。

### 同时从官方权重转换模型

没有运行资产时，下面是最短的转换骨架。它会生成 text reference、vision reference 和所有正式 ncnn 子图；完整命令解释、产物映射和故障处理见第 11 章。

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt

huggingface-cli download tencent/Youtu-VL-4B-Instruct \
  --local-dir assets/hf/Youtu-VL-4B-Instruct

venv/bin/python export/youtu_text_reference.py \
  --only en_short --dtype fp32 --capture-decoder-io \
  --capture-decode-hidden-states --no-compress

venv/bin/python export/youtu_vl_vision_embed_probe.py \
  --only coco_cats:describe --max-image-patches 512 --dtype fp32 \
  --output-dir assets/youtu_vl_test/vision_embeds_smoke --no-compress
```

```bash
# text boundary graphs
venv/bin/python export/youtu_vl_export.py \
  --model assets/hf/Youtu-VL-4B-Instruct --dtype fp32 \
  --target embed_tokens --trace --run-pnnx --pnnx venv/bin/pnnx

venv/bin/python export/youtu_vl_export.py \
  --model assets/hf/Youtu-VL-4B-Instruct --dtype fp32 \
  --target lm_head --trace --run-pnnx \
  --allow-large-lm-head-pnnx --pnnx venv/bin/pnnx

venv/bin/python export/youtu_final_norm_probe.py \
  --model assets/hf/Youtu-VL-4B-Instruct \
  --trace --run-pnnx --pnnx venv/bin/pnnx

# 40-layer decoder: decode and dynamic prefill
venv/bin/python export/youtu_full_decoder_probe.py \
  --model assets/hf/Youtu-VL-4B-Instruct --mode decode \
  --trace --run-pnnx --patch-param --pnnx venv/bin/pnnx
venv/bin/python export/youtu_full_decoder_probe.py \
  --model assets/hf/Youtu-VL-4B-Instruct --mode prefill \
  --trace --run-pnnx --patch-param --pnnx venv/bin/pnnx

# dynamic SigLIP2 encoder and merger
venv/bin/python export/youtu_vl_vision_dynamic_export.py \
  --model assets/hf/Youtu-VL-4B-Instruct \
  --input-npz assets/youtu_vl_test/vision_embeds_smoke/coco_cats_describe.npz \
  --trace --run-pnnx --patch-param --pnnx venv/bin/pnnx
```

最后按 `release/youtu-vl-ncnn-fp32/ASSET_MANIFEST.json` 装配文件、保留两组硬链接，并运行第 11 章的动态 prefill 与图文 token parity。完整 FP32 转换通常需要至少 200GB 临时磁盘和约 64GB 内存；`lm_head` 与 40 层 decoder 不应并行转换，以免 OOM。

## 1. 项目要解决什么问题

Youtu-VL-4B-Instruct 是一个视觉语言模型。它既能读文字，也能看图片，然后像普通聊天模型一样逐字生成回答。

官方模型主要运行在 PyTorch/Hugging Face 环境中。这个环境适合研究和快速开发，但部署时通常需要 Python、PyTorch、Transformers 等较重的依赖。ncnn 是腾讯开源的轻量级神经网络推理框架，主要面向 C++ 和端侧部署。

本项目的目标是：

1. 使用 pnnx 把 `tencent/Youtu-VL-4B-Instruct` 的核心计算转换为 ncnn 模型。
2. 使用尽可能少的第三方依赖，在 C++ 中完成图片读取、预处理、tokenizer、模型推理和文本生成。
3. 在相同输入下，让 ncnn 生成的 token 序列和 PyTorch 原模型一致。
4. 使用 CMake 构建，并至少保证 Linux 和 Windows 可以编译、运行基础测试。
5. 整理成可以公开维护的 GitHub 仓库。

当前已经打通的正式推理路径是：

```text
原始图片 + 用户问题
        |
        v
C++ 图片解码和 SigLIP2 预处理
        |
        v
动态长度 SigLIP2 ncnn encoder
        |
        v
post-layernorm + merger ncnn
        |
        v
图像 embedding 注入文本 token embedding
        |
        v
动态长度 40 层 ncnn decoder prefill
        |
        v
带 KV cache 的逐 token decode
        |
        v
final RMSNorm + lm_head + argmax
        |
        v
C++ tokenizer 解码为文本
```

## 2. 先理解几个基础概念

### 2.1 什么是 token

模型不直接读取“文字”，而是读取整数。tokenizer 会把文本切成 token，再把每个 token 映射为整数 ID。

例如：

```text
"Describe this image."
    -> tokenizer
[42546, 469, 2870, 13]
```

这些数字本身没有语言含义，只是词表中的索引。模型生成时也先输出 token ID，最后再由 tokenizer 还原为文字。

### 2.2 什么是 tensor

tensor 可以理解为“多维数组”。图片、token、模型权重、中间特征都用 tensor 表示。

常见形状示例：

```text
token IDs:       [batch, sequence]
text embedding:  [batch, sequence, hidden_size]
image patches:   [batch, patch_count, patch_features]
logits:          [batch, sequence, vocabulary_size]
```

本模型的文本隐藏维度 `hidden_size` 是 2560，词表大小是 283386，decoder 有 40 层。

### 2.3 什么是 embedding

token ID 只是整数，不能直接参与神经网络计算。`embed_tokens` 会把每个 ID 转换为长度 2560 的浮点向量，这个向量叫 token embedding。

图像经过视觉模型后，也会变成同样宽度的向量。这样图片信息和文字信息就能一起送入语言模型。

### 2.4 什么是 Transformer decoder

decoder 是语言模型的主体。本项目中的 decoder 有 40 层，每层大致包含：

```text
RMSNorm
  -> Self Attention
  -> Residual Add
  -> RMSNorm
  -> MLP
  -> Residual Add
```

Self Attention 用来判断当前 token 应该关注前文哪些位置。MLP 则负责进一步变换每个位置的特征。

### 2.5 什么是 RoPE

Attention 本身不知道 token 的先后顺序。RoPE，即 Rotary Position Embedding，会把位置信息旋转编码到 Query 和 Key 中。

Youtu-VL 的文本和视觉部分都使用位置编码，但视觉侧还涉及二维 patch 网格和 window 顺序，因此比普通文本模型更复杂。

### 2.6 什么是 KV cache

模型生成回答时，每次只新增一个 token。如果每一步都重新计算全部历史文本，会非常慢。

Attention 中历史 token 的 Key 和 Value 可以缓存起来：

```text
第 1 步：计算 token 1，保存 K1/V1
第 2 步：只计算 token 2，复用 K1/V1
第 3 步：只计算 token 3，复用 K1/V1、K2/V2
```

这个缓存就是 KV cache。

### 2.7 什么是 prefill 和 decode

生成过程分成两部分：

- `prefill`：一次处理完整问题，例如 136 个 prompt token，并建立 KV cache。
- `decode`：之后每次只输入一个新 token，复用 KV cache 继续生成。

prefill 需要支持动态 sequence 长度；decode 的输入长度通常固定为 1，但 cache 长度会不断增加。

### 2.8 什么是 logits 和 greedy decode

`lm_head` 会把长度 2560 的隐藏向量映射到 283386 个词表分数，这些分数叫 logits。

当前 runner 使用 greedy decode：每一步直接选择分数最高的 token。

```text
next_token = argmax(logits)
```

greedy decode 是确定性的，非常适合做 PyTorch 和 ncnn 一致性测试。

### 2.9 PyTorch、pnnx 和 ncnn 分别做什么

| 工具 | 在项目中的作用 |
| --- | --- |
| PyTorch/Hugging Face | 运行官方模型，提供“正确答案”和原始权重 |
| TorchScript | 把 Python 模型包装成较稳定的计算图 |
| pnnx | 把 TorchScript 图转换成 pnnx/ncnn 图 |
| ncnn | 在 C++ 中加载 `.param` 和 `.bin` 完成推理 |

ncnn 模型通常由两个文件组成：

- `.param`：描述网络层、连接关系、输入输出名称和参数。
- `.bin`：保存模型权重。

## 3. Youtu-VL 怎样把图片交给语言模型

### 3.1 图片先被切成 patch

SigLIP2 不直接处理任意宽高的整张图片。图片先 resize 到 patch size 的整数倍，再切成 `16 x 16` patch。

每个 patch 展开后包含：

```text
16 x 16 x 3 = 768
```

所以视觉 encoder 的 patch 输入宽度是 768。

### 3.2 2x2 patch 合并

Youtu-VL 的 merger 会把相邻 `2 x 2` patch 合并为一个图像 token。因此：

```text
image_token_count = patch_count / 4
```

例子：

| 图片 | resize 后网格 | patch 数 | image token 数 |
| --- | ---: | ---: | ---: |
| `coco_cats.jpg` | `18 x 24` | 432 | 108 |
| `synthetic_receipt.png` | `24 x 20` | 480 | 120 |

### 3.3 图片在 prompt 中的表示

processor 会在用户问题前插入特殊 token：

```text
<|vision_start|>
<|image_pad|> x image_token_count
<|vision_end|>
```

语言模型先正常计算所有 token 的 embedding，然后把 `<|image_pad|>` 对应的 embedding 替换为视觉模型输出。

所以图文融合不是简单地“把图片放到 prompt 字符串里”，而是在 embedding 层完成精确替换。

## 4. 最终运行架构

```mermaid
flowchart TD
    A["原始图片"] --> B["stb_image 解码"]
    B --> C["resize / normalize / patch flatten"]
    C --> D["C++ 计算 window index、RoPE、attention mask"]
    D --> E["动态 SigLIP2 encoder ncnn"]
    E --> F["反向恢复 window 顺序"]
    F --> G["post-layernorm + merger ncnn"]
    G --> H["image embeddings"]

    I["用户 prompt"] --> J["C++ byte-level BPE tokenizer"]
    J --> K["embed_tokens ncnn"]
    H --> L["替换 image_pad embedding"]
    K --> L

    L --> M["动态 40 层 decoder prefill ncnn"]
    M --> N["KV cache"]
    M --> O["final norm + lm_head"]
    O --> P["argmax token"]
    P --> Q["单 token decoder + KV cache"]
    N --> Q
    Q --> O
    P --> R["tokenizer decode"]
```

正式 FP32 运行资产位于：

```text
release/youtu-vl-ncnn-fp32/
├── models/text/
├── models/vision/
├── tokenizer/tokenizer.json
├── licenses/
├── ASSET_MANIFEST.json
└── README.zh-CN.md
```

## 5. 实现过程

### 阶段 1：先建立 PyTorch“尺子”

模型移植最危险的做法是：先转换完整模型，最后只看生成文本是否“差不多”。一旦不一致，很难知道错误发生在哪一层。

本项目先用 `youtu_text_reference.py` 和 `youtu_vl_reference.py` 保存 PyTorch 中间结果，包括：

- tokenizer 输出；
- text embedding；
- 每层 decoder 输入输出；
- attention mask、位置和 KV cache；
- final norm 与 logits；
- 图片 processor 输出；
- vision hidden state 和 image embedding；
- prefill 与多个 decode step 的 token。

这些 `.npz` dump 相当于移植过程中的单元测试基准。中间 dump 已从发布仓库清理，但脚本仍可重新生成。

### 阶段 2：先转换最简单的 text 边界

最先处理的是：

```text
input_ids -> embed_tokens -> inputs_embeds
hidden_states -> lm_head -> logits
```

这两个模块结构简单，没有动态 cache 和复杂控制流，适合先确认：

- pnnx 工具链能工作；
- ncnn 权重排列正确；
- Python ncnn 与 PyTorch 数值可以对齐；
- tied embedding/lm_head 权重可以共享。

发布目录中 `embed_tokens` 和 `lm_head` 的 `.bin` 使用硬链接共享物理存储。

### 阶段 3：从单 decoder layer 开始

直接调试 40 层大图非常困难，因此先导出 layer 0。

这一阶段确定了：

- decoder layer 的输入输出边界；
- RoPE 表的输入形式；
- attention mask 维度；
- ncnn 中 KV cache 的 sequence 轴；
- pnnx 生成图中需要修补的 no-op 和 concat 轴；
- ncnn tensor 维度与 PyTorch tensor 维度的对应方式。

单层成功后，流水线推广到 0-39 层，并逐层做 PyTorch/ncnn parity。

早期在后层出现的误差增长并不等于“某层逻辑完全错误”。40 层网络会累积浮点误差，因此测试同时关注：

- `max_abs`；
- mean/rms error；
- top-k logits；
- 最终 argmax token 是否一致。

### 阶段 4：C++ 逐层 runner

单层图稳定后，C++ runner 最初按 40 个文件逐层加载和执行。

这条路径验证了：

```text
tokenizer -> embed -> layer 0 ... layer 39 -> norm -> lm_head
```

但逐层网络存在明显性能问题：

- 网络加载次数多；
- blob 复制和 extractor 创建开销多；
- 不能充分优化跨层图结构。

因此它只适合作为调试路径，不适合作为最终推理结构。

### 阶段 5：合并为单个 40 层 decoder 大图

项目随后导出单个 40 层 decoder 图，形式更接近 ncnn_llm：

```text
hidden_states + mask + RoPE + KV cache
    -> 40 层 decoder
    -> hidden_states + 新 KV cache
```

decode 图每次处理一个 token。KV cache 作为多输入/多输出 blob 传入和取回。

ncnn/pnnx 对长度为 0 的 cache 支持不稳定，所以第一个 token 使用一个会被 mask 掉的 dummy cache slot。第一次执行结束后，runner 删除 dummy 前缀，后续 cache 就是正常长度。

### 阶段 6：动态 sequence prefill

早期 prefill 使用 `s33`、`s64`、`s128` 等固定 bucket。输入较短时需要补零，输入超过 bucket 时需要另一个模型文件。

最终方案保留一套权重，把 `.param` 改为动态 sequence 图：

```text
真实 prompt 长度 N
    -> 动态 causal mask [N, N]
    -> 动态 RoPE [N, ...]
    -> 一次执行完整 40 层
```

prefill 和 decode 的权重逐字节相同，因此发布目录中这两个 16GB `.bin` 也是硬链接。逻辑文件有两个，物理数据只有一份。

### 阶段 7：文本端到端 token 对齐

`youtu_e2e_token_parity.py` 会：

1. 用 Hugging Face tokenizer 构造 prompt IDs；
2. 用 PyTorch greedy 生成多个 token；
3. 调用 C++ runner；
4. 解析 C++ 输出的 token IDs；
5. 比较 prompt 和 generated token 序列。

这一步证明文本链路已经从“局部 tensor 接近”推进到“最终离散结果一致”。

### 阶段 8：先用 NPZ 桥接视觉侧

视觉接入先不急着转换 SigLIP2，而是由 PyTorch 生成 `merged_inputs_embeds`，再交给 ncnn decoder。

这条桥接路径回答了一个关键问题：

> 如果 image embedding 完全正确，现有文本 decoder 能否生成正确 token？

答案确认后，再单独处理 vision，问题范围更小。

### 阶段 9：固定长度 vision 图

SigLIP2 forward 中包含依赖图片网格的 Python 控制流：

- window index；
- cumulative sequence lengths；
- 二维 RoPE；
- window/full attention mask；
- patch reorder。

直接 trace 完整模型时，pnnx 可能崩溃、OOM，或者留下 ncnn 不支持的动态 index 层。

第一个可行方案是固定 patch 数，把所有网格相关内容折叠为常量。这证明了 SigLIP2 和 merger 权重转换本身是正确的，但图只能接受一种图片形状。

### 阶段 10：动态 patch 长度 vision 图

最终把视觉图拆为两部分：

```text
C++：网格、window index、RoPE、mask、重排
ncnn：SigLIP2 的高成本神经网络计算
C++：恢复原 patch 顺序
ncnn：post-layernorm + merger
```

动态 encoder 的运行时输入是：

| 输入 | 含义 |
| --- | --- |
| `in0` | window 顺序的 patch values `[seq, 768]` |
| `in1` | RoPE cosine table |
| `in2` | RoPE sine table |
| `in3` | window attention mask |
| `in4` | full attention mask |

这样模型权重只导出一次，图片 patch 数可以在运行时变化。

### 阶段 11：在 C++ 中重写图片预处理

C++ runner 实现了：

1. JPEG/PNG/BMP 解码；
2. 按最大 patch 数选择 resize 尺寸；
3. 抗锯齿双线性缩放；
4. `[0, 255] -> [-1, 1]` 归一化；
5. 按 Youtu-VL 的 2x2 merge 顺序 flatten patch；
6. `pixel_attention_mask`；
7. `spatial_shapes`；
8. image token 数计算。

JPEG 由 stb_image 解码，而 PyTorch processor 通常经过 PIL/torchvision，个别像素可能相差 1-2 个整数值。项目因此不仅比较 pixel `max_abs`，还继续检查 image embedding 和最终 token。

### 阶段 12：多样本完整图文对齐

`youtu_vl_e2e_token_parity.py` 一次加载 PyTorch 模型，然后遍历 manifest：

- 图片描述；
- 物体计数；
- 街景物体；
- 收据 OCR；
- 中文标牌；
- 图表问答。

测试既比较 C++/PyTorch prompt IDs，也比较 generated IDs。这样 image token 数错误不会被最终文本偶然一致掩盖。

收据样本曾暴露一个典型问题：Python resize scale 使用双精度，而 C++ 最初使用单精度。反复执行 `scale -= 0.02` 后，两端跨过了不同的 `ceil` 边界：

```text
错误 C++：440 patches / 110 image tokens
正确结果：480 patches / 120 image tokens
```

把尺寸搜索改为 double 后，prompt IDs 和连续生成 token 恢复一致。

## 6. C++ runner 的内部结构

正式 runner 的入口是 `cpp/youtu_ncnn_decode_runner.cpp`。实现按职责拆为 common、tokenizer、model paths、vision、generation、CLI 和 app 七组标准 `.h/.cpp` 模块，由 CMake 分别编译。入口文件只调用 `youtu::run_app()`。

### 6.1 路径和发布目录发现

runner 按以下优先级找项目根目录：

1. `--root`；
2. 环境变量 `YOUTU_VL_ROOT`；
3. 从可执行文件位置向上搜索；
4. 从当前目录向上搜索。

如果找到 `release/youtu-vl-ncnn-fp32`，就自动使用其中的 text、vision 和 tokenizer 文件。

### 6.2 NPZ/NPY 读取器

runner 内置一个小型 NPZ/NPY 读取器，依赖 zlib。它只用于历史 parity/debug 模式，不是正式原图推理所必需的数据来源。

### 6.3 Tokenizer

C++ tokenizer 直接读取 Hugging Face `tokenizer.json`，实现：

- JSON 字符串解析；
- vocabulary 和 added tokens；
- byte-level 映射；
- BPE merge；
- special token 保留；
- token ID 到 UTF-8 文本解码；
- Youtu-VL chat template 拼接。

### 6.4 ncnn tensor 适配

PyTorch 和 ncnn 对多维 tensor 的存储与维度解释不完全一致。runner 提供 Tensor/ncnn::Mat 转换、shape 校验和输出复制，确保 mask、cache 和 hidden state 进入正确轴。

### 6.5 Vision runtime input

`make_vision_runtime_inputs` 根据 `spatial_shapes` 构造：

- window index；
- reverse index；
- window cumulative lengths；
- full cumulative lengths；
- cosine/sine RoPE；
- window/full mask。

`run_dynamic_vision_net` 执行 encoder，恢复顺序，再执行 post-merger。

### 6.6 RunnerContext

`RunnerContext` 管理文本侧：

- embed 网络文件；
- full decoder decode 网络；
- full decoder prefill 网络；
- final norm；
- lm_head；
- 40 层 KV cache；
- dummy cache 初始化和裁剪；
- prefill/decode 的 ncnn extractor 调用。

### 6.7 生成循环

生成过程可以简化为：

```cpp
logits = prefill(prompt_embeds);
for (int step = 0; step < max_new_tokens; ++step) {
    int token = argmax(logits);
    generated.push_back(token);
    if (token == eos_token_id) break;
    logits = decode_one_token(token, kv_cache);
}
```

## 7. 数值一致性怎样验证

项目不是只做一种测试，而是逐级缩小问题范围。

### 7.1 Level 1：输入一致

- prompt string；
- prompt token IDs；
- image token 数；
- resize 尺寸；
- patch values、mask 和 spatial shapes。

### 7.2 Level 2：模块一致

- embed output；
- 单 decoder layer output；
- KV cache key/value；
- final norm；
- lm_head logits；
- vision hidden state；
- image embedding。

### 7.3 Level 3：组合路径一致

- 40 层逐层 stack；
- 单个 40 层大图；
- 动态 prefill vs 逐 token prefill；
- PyTorch image embedding + ncnn text decoder；
- ncnn vision + ncnn decoder。

### 7.4 Level 4：最终 token 一致

最终标准不是浮点完全相等，而是：

```text
PyTorch generated token IDs == ncnn generated token IDs
```

已经验证的代表性 3-token 结果包括：

| 样本 | PyTorch/ncnn token IDs | 解码片段 |
| --- | --- | --- |
| 猫图描述 | `[10392, 5240, 1896]` | `Two tabby` |
| 数猫 | `[4356, 516, 4806]` | `There are **` |
| 收据 OCR | `[9212, 371, 290]` | `Here is the` |

完整 manifest 的长序列/EOS 测试仍是后续验收项。

发布目录清理后的猫图单 token smoke 记录为：vision 约 5.85 秒，136-token 动态 prefill 约 21.8 秒，首 token 为 `10392`（`Two`）。这是当前 macOS ARM64、默认 4 线程的一次功能性记录，不是经过预热和多轮统计的正式性能 benchmark。

## 8. 仓库目录和文件说明

### 8.1 根目录文件

| 文件 | 用途 |
| --- | --- |
| `README.zh-CN.md` | 项目入口、当前状态、快速构建和仓库说明 |
| `ROADMAP.zh-CN.md` | 已完成阶段和剩余工作 |
| `CMakeLists.txt` | 仓库根 CMake 入口，进入 `cpp/` |
| `CMakePresets.json` | `ncnn-source` 和 `system-ncnn` 配置/构建/测试 preset |
| `requirements.txt` | PyTorch 参考、导出和 parity 所需 Python 依赖 |
| `.gitmodules` | 固定 `third_party/ncnn` submodule URL |
| `.gitignore` | 排除模型、HF 权重、venv、build 和 dump |
| `.gitattributes` | 文本换行和二进制文件规则 |
| `THIRD_PARTY_NOTICES.md` | ncnn、Youtu-VL、ncnn_llm、stb_image 第三方说明 |
| `.github/workflows/build.yml` | Linux/Windows CMake 编译和 CTest |

### 8.2 `cpp/`

| 文件 | 用途 |
| --- | --- |
| `cpp/youtu_ncnn_decode_runner.cpp` | C++ runner 的最小 main 入口 |
| `cpp/youtu_runner_common.h/.cpp` | Tensor、NPZ、ncnn Mat 适配、mask/RoPE 和数值诊断 |
| `cpp/youtu_tokenizer.h/.cpp` | tokenizer.json、byte-level BPE 和文本解码 |
| `cpp/youtu_model_paths.h/.cpp` | 正式图和历史 parity 图的文件命名 |
| `cpp/youtu_vision.h/.cpp` | 图片预处理、动态 vision 输入、merger 和 embedding 注入 |
| `cpp/youtu_generation.h/.cpp` | ncnn 网络生命周期、KV cache、prefill 和 decode |
| `cpp/youtu_cli.h/.cpp` / `cpp/youtu_app.h/.cpp` | 参数解析和顶层运行模式编排 |
| `cpp/CMakeLists.txt` | 构建 runner，接入源码 ncnn 或系统 ncnn，查找 zlib/stb_image |
| `cpp/README.zh-CN.md` | C++ 构建参数、调试模式和运行命令参考 |

### 8.3 `docs/`

| 文件 | 用途 |
| --- | --- |
| `TECHNICAL_REPORT.zh-CN.md` | 本文，完整技术背景、实现过程、文件索引和使用方法 |
| `PROJECT_TASK_DESCRIPTION.zh-CN.md` | 最初任务边界和对齐原则 |
| `COMPLETED_TASKS.zh-CN.md` | 已完成与未完成事项 |
| `NCNN_LLM_CODEBASE_REPORT.zh-CN.md` | 对 ncnn_llm 参考架构的简要分析 |

### 8.4 `assets/`

`assets` 现在只保留轻量测试资料，不再保存几十 GB 中间模型。

| 路径 | 用途 |
| --- | --- |
| `assets/youtu_text_test/text_manifest.json` | text-only 测试样本定义 |
| `assets/youtu_text_test/e2e_token_parity_smoke.json` | 文本 token parity 历史结果 |
| `assets/youtu_vl_test/image_manifest.json` | 图片、prompt 和样本 ID 定义 |
| `assets/youtu_vl_test/images/` | 猫图、街景、OCR、中文和图表测试图片 |
| `assets/youtu_vl_test/e2e_token_parity_*.json` | 图文 token parity 结果 |
| `assets/youtu_tokenizer_probe/*.json` | 各图文样本的 processor/tokenizer 参考 |

### 8.5 `release/`

| 文件或目录 | 用途 |
| --- | --- |
| `release/youtu-vl-ncnn-fp32/models/text/` | 正式文本 ncnn param/bin，本地存在但 Git 忽略 |
| `release/youtu-vl-ncnn-fp32/models/vision/` | 正式动态 vision ncnn param/bin，本地存在但 Git 忽略 |
| `release/youtu-vl-ncnn-fp32/tokenizer/` | 正式 tokenizer，本地存在但 Git 忽略 |
| `ASSET_MANIFEST.json` | 每个运行文件的路径、字节数、SHA-256 和硬链接关系 |
| `README.zh-CN.md` | 发布包布局和运行方法 |
| `licenses/Youtu-VL-LICENSE.txt` | 上游模型许可证副本 |

### 8.6 `third_party/`

| 路径 | 用途 |
| --- | --- |
| `third_party/ncnn` | Git submodule，固定到项目验证过的 ncnn commit |

`ncnn_llm` 只用于参考设计，不参与编译，因此没有作为 submodule。需要阅读时单独 clone 即可。

## 9. `export/` 下每个脚本的用途

这些脚本主要面向模型移植开发者。普通使用者只运行 C++ runner，不需要执行它们。

### 9.1 参考数据和 tokenizer

| 文件 | 用途与使用时机 |
| --- | --- |
| `youtu_text_reference.py` | 运行官方 text-only 路径，保存 embed、40 层 decoder、cache、norm、logits 和 token dump；重新做文本导出时先运行 |
| `youtu_vl_reference.py` | 运行官方图文路径，保存 processor、vision、merger、prefill 和 decode 参考；重新做 vision parity 时使用 |
| `youtu_vl_tokenizer_probe.py` | 不跑完整模型，只生成图文 prompt、token IDs、特殊 token 位置和 processor 元数据 |
| `youtu_vl_vision_embed_probe.py` | 导出 image embeds、text embeds 和合并后的 `merged_inputs_embeds`，用于视觉接入桥接 |

### 9.2 Text 图导出

| 文件 | 用途与使用时机 |
| --- | --- |
| `youtu_vl_export.py` | embed_tokens 和 lm_head 的基础 TorchScript/pnnx 导出入口 |
| `youtu_decoder_wrapper_probe.py` | 只在 PyTorch 中验证 flattened decoder 输入输出边界，不导出模型 |
| `youtu_decoder_layer_probe.py` | 导出和检查单个 decoder layer，是定位 attention/cache 问题的最小工具 |
| `youtu_full_decoder_probe.py` | 导出单个 40 层 ncnn_llm 风格 decoder 大图 |
| `youtu_final_norm_probe.py` | 单独导出 final RMSNorm |
| `patch_ncnn_param.py` | 修补 pnnx 生成的 ncnn param，例如移除 no-op、自定义层、修正 cache concat/输入输出 |

### 9.3 Text 数值检查

| 文件 | 用途与使用时机 |
| --- | --- |
| `youtu_ncnn_embed_parity.py` | 比较 ncnn embed 与 PyTorch embedding |
| `youtu_ncnn_decoder_parity.py` | 比较 decoder decode-step 输出与 dump |
| `youtu_ncnn_decoder_layer_parity.py` | 比较一个指定 ncnn layer 与 PyTorch 同层 |
| `youtu_ncnn_decoder_stack_parity.py` | 顺序执行 40 个单层 ncnn 图，观察误差如何逐层累积 |
| `youtu_ncnn_full_decoder_parity.py` | 比较单个 40 层大图与 PyTorch decode dump |
| `youtu_ncnn_prefill_parity.py` | 比较完整 prefill 图、cache 和 next token |
| `youtu_ncnn_lm_head_parity.py` | 比较 lm_head logits/top-k/argmax |
| `youtu_dynamic_prefill_smoke.py` | 批量检查不同 prompt 长度是否走动态 prefill，并记录耗时 |
| `youtu_e2e_token_parity.py` | PyTorch 与 C++ 的 text-only 多 token greedy 对齐 |

### 9.4 Vision 图导出和检查

| 文件 | 用途与使用时机 |
| --- | --- |
| `youtu_vl_vision_dynamic_export.py` | 当前动态方案：导出 encoder 和 post-merger，网格/RoPE/mask 由 C++ 输入 |
| `_youtu_vision_export_utils.py` | 动态 vision 导出器复用的私有路径、pnnx 和数值统计辅助函数，不直接运行 |
| `youtu_vl_e2e_token_parity.py` | 遍历图文 manifest，比较 PyTorch 与完整 C++ ncnn prompt IDs 和 generated IDs |

## 10. 普通用户怎样构建和运行

### 10.1 克隆源码

```bash
git clone --recurse-submodules https://github.com/AtomAlpaca/Youtu-VL-ncnn.git
cd Youtu-VL-ncnn
```

如果克隆时忘了 submodule：

```bash
git submodule update --init --recursive
```

### 10.2 准备运行资产

Git 仓库不包含约 20GB 的 FP32 模型文件。模型发布后，需要把文件放成：

```text
release/youtu-vl-ncnn-fp32/models/text/
release/youtu-vl-ncnn-fp32/models/vision/
release/youtu-vl-ncnn-fp32/tokenizer/tokenizer.json
```

文件名和 SHA-256 见：

```text
release/youtu-vl-ncnn-fp32/ASSET_MANIFEST.json
```

目前 GitHub Release 下载 URL 尚未发布，这是项目当前最直接的使用门槛。

### 10.3 Linux/macOS 构建

准备 CMake、C++17 编译器、zlib，然后执行：

```bash
cmake --preset ncnn-source
cmake --build --preset ncnn-source --parallel 4
ctest --preset ncnn-source
```

可执行文件通常位于：

```text
cpp/build-release/cpp/youtu_ncnn_decode_runner
```

### 10.4 Windows 构建

Windows CI 使用 MSVC 和 vcpkg zlib：

```powershell
vcpkg install zlib:x64-windows-static

cmake --preset ncnn-source `
  -DCMAKE_TOOLCHAIN_FILE="$env:VCPKG_INSTALLATION_ROOT/scripts/buildsystems/vcpkg.cmake" `
  -DVCPKG_TARGET_TRIPLET=x64-windows-static

cmake --build --preset ncnn-source --config Release --parallel 4
ctest --preset ncnn-source -C Release
```

GitHub Actions 已验证 Linux 和 Windows 都能完成 configure、build 和 CTest。

首轮公开 CI 结果：

- Linux：6 分 13 秒；
- Windows：11 分 11 秒；
- 记录：<https://github.com/AtomAlpaca/Youtu-VL-ncnn/actions/runs/29096107377>。

### 10.5 从图片生成文本

```bash
cpp/build-release/cpp/youtu_ncnn_decode_runner \
  --image assets/youtu_vl_test/images/coco_cats.jpg \
  --prompt "Describe this image in one sentence." \
  --full-decoder-ncnn \
  --max-new-tokens 8
```

### 10.6 OCR 示例

```bash
cpp/build-release/cpp/youtu_ncnn_decode_runner \
  --image assets/youtu_vl_test/images/synthetic_receipt.png \
  --prompt "Read the visible receipt text." \
  --full-decoder-ncnn \
  --max-new-tokens 16
```

### 10.7 纯文本输入

```bash
cpp/build-release/cpp/youtu_ncnn_decode_runner \
  --prompt "Briefly explain ncnn." \
  --full-prefill-ncnn \
  --full-decoder-ncnn \
  --max-new-tokens 16
```

### 10.8 只测试 tokenizer

```bash
cpp/build-release/cpp/youtu_ncnn_decode_runner \
  --prompt "hello" \
  --tokenize-only
```

### 10.9 指定独立发布包位置

如果 runner 与仓库不在一起：

```bash
YOUTU_VL_ROOT=/path/to/youtu-vl-ncnn-fp32 \
  /path/to/youtu_ncnn_decode_runner \
  --image image.jpg \
  --prompt "Describe this image." \
  --full-decoder-ncnn
```

也可以使用 `--root /path/to/youtu-vl-ncnn-fp32`。

## 11. 从零开始构建 ncnn 模型

这一节描述的不是“下载已经转换好的 `.param/.bin`”，而是从官方 Hugging Face 权重重新得到本项目完整 FP32 ncnn 运行集。完整过程为：

```text
HF safetensors + tokenizer + 测试图片
    -> PyTorch reference NPZ
    -> TorchScript 子图
    -> pnnx/ncnn param + bin
    -> 动态 shape param 修补
    -> 子图 parity
    -> C++ 端到端 token parity
    -> release/youtu-vl-ncnn-fp32/
```

不要跳过 reference 和 parity：pnnx 成功退出只说明“生成了文件”，不代表 tensor 布局、动态轴、KV cache 或最终 token 正确。

### 11.1 机器和磁盘准备

FP32 转换会同时存在 HF 权重、NPZ、TorchScript、pnnx 中间图和 ncnn 权重。项目清理前的中间资产曾达到约 173GB，因此建议准备：

- 至少 200GB 可用磁盘；
- 64GB 内存更稳妥，尤其是 40 层 decoder 和 lm_head 转换；
- CUDA GPU 可加速 PyTorch reference，但不是 pnnx 转换的硬要求；
- CMake、C++17 编译器、Git 和 Hugging Face CLI；
- 转换过程中不要同时启动多个大型 pnnx 任务。

如果资源有限，应按 `embed -> final norm -> vision -> decoder -> lm_head` 顺序逐项执行，并在每项 parity 通过后删除对应 `.pt/.pnnx.onnx/.pnnx.bin` 中间文件。不要删除最终 `.ncnn.param/.ncnn.bin`。

### 11.2 克隆源码并固定依赖版本

```bash
git clone --recurse-submodules https://github.com/AtomAlpaca/Youtu-VL-ncnn.git
cd Youtu-VL-ncnn
git submodule update --init --recursive

python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows 激活环境：

```powershell
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

当前验证环境的重要版本是：

```text
transformers 4.57.1
pnnx        20260526
ncnn Python 1.0.20260526
ncnn C++    13b6d5318c73be53bb386fa51e8067615d0eb7c1
```

`requirements.txt` 把 Transformers 限制在模型卡建议的 `>=4.56.0,<=4.57.1`。若新版 pnnx 生成不同图结构，现有 param patch 可能需要重新审查，而不是直接沿用。

确认环境：

```bash
venv/bin/python -c "import torch, transformers, pnnx, ncnn; print(torch.__version__, transformers.__version__, pnnx.__version__, ncnn.__version__)"
venv/bin/pnnx 2>&1 | head
git -C third_party/ncnn rev-parse HEAD
```

### 11.3 下载官方模型并准备测试图片

```bash
HF_HUB_ENABLE_HF_TRANSFER=1 huggingface-cli download \
  tencent/Youtu-VL-4B-Instruct \
  --local-dir assets/hf/Youtu-VL-4B-Instruct
```

确认以下内容存在：

```text
assets/hf/Youtu-VL-4B-Instruct/config.json
assets/hf/Youtu-VL-4B-Instruct/model-*.safetensors
assets/hf/Youtu-VL-4B-Instruct/tokenizer.json
assets/youtu_vl_test/images/coco_cats.jpg
assets/youtu_vl_test/images/synthetic_receipt.png
```

`assets/youtu_text_test/text_manifest.json` 和 `assets/youtu_vl_test/image_manifest.json` 默认指向这个本地模型目录。换路径时可以修改 manifest，也可以给导出脚本传 `--model /absolute/path`。

### 11.4 生成文本 PyTorch reference

decoder、final norm、embed 和 lm_head 导出都依赖文本 reference 的 shape 或中间 tensor：

```bash
venv/bin/python export/youtu_text_reference.py \
  --only en_short \
  --dtype fp32 \
  --max-new-tokens 3 \
  --capture-decoder-io \
  --capture-decode-hidden-states \
  --no-compress
```

输出位于：

```text
assets/youtu_text_test/dumps/en_short.npz
assets/youtu_text_test/dumps/metadata.json
```

`--no-compress` 会占用更多磁盘，但生成和读取速度快；磁盘紧张时可去掉。此时先记录 PyTorch 的 `generated_new_ids`，它是最终 ncnn token 对齐的正确答案。

### 11.5 生成视觉 reference

先生成完整图文基准：

```bash
venv/bin/python export/youtu_vl_reference.py \
  --only coco_cats:describe \
  --max-image-patches 512 \
  --max-new-tokens 3 \
  --dtype fp32 \
  --capture-vision-last-hidden \
  --no-compress
```

动态 vision exporter 使用 `vision_embeds_smoke` 中更专门的输入，因此还要执行：

```bash
venv/bin/python export/youtu_vl_vision_embed_probe.py \
  --only coco_cats:describe \
  --max-image-patches 512 \
  --dtype fp32 \
  --output-dir assets/youtu_vl_test/vision_embeds_smoke \
  --no-compress
```

关键文件是 `assets/youtu_vl_test/vision_embeds_smoke/coco_cats_describe.npz`，其中保存 `pixel_values`、`spatial_shapes`、`image_embeds` 和 image token 位置。

### 11.6 导出 embed_tokens 和 lm_head

先转换较小、风险较低的 embedding：

```bash
venv/bin/python export/youtu_vl_export.py \
  --model assets/hf/Youtu-VL-4B-Instruct \
  --dtype fp32 \
  --target embed_tokens \
  --trace --run-pnnx \
  --pnnx venv/bin/pnnx
```

再单独转换 lm_head：

```bash
venv/bin/python export/youtu_vl_export.py \
  --model assets/hf/Youtu-VL-4B-Instruct \
  --dtype fp32 \
  --target lm_head \
  --trace --run-pnnx \
  --allow-large-lm-head-pnnx \
  --pnnx venv/bin/pnnx
```

结果默认进入 `assets/youtu_text_export/`。lm_head 投影到 283386 维词表，转换会创建很大的临时文件，必须用显式开关确认。模型的 embed/lm_head 权重是 tied weights，因此最终发布时两个 `.bin` 可以使用硬链接，但两个 `.param` 不能互换。

立即做边界 parity：

```bash
venv/bin/python export/youtu_ncnn_embed_parity.py --help
venv/bin/python export/youtu_ncnn_lm_head_parity.py --help
```

### 11.7 导出 final RMSNorm

```bash
venv/bin/python export/youtu_final_norm_probe.py \
  --model assets/hf/Youtu-VL-4B-Instruct \
  --trace --run-pnnx \
  --pnnx venv/bin/pnnx
```

脚本先比较 wrapper 与 reference，再生成 `youtu_decoder_final_norm.ncnn.param/.bin`，最后在 Python ncnn 中再次比较输出。

### 11.8 可选：先做单层 decoder 调试

首次适配新的 PyTorch、Transformers 或 pnnx 版本时，不建议直接相信 40 层大图。先跑 layer 0，再推广到全部层：

```bash
venv/bin/python export/youtu_decoder_layer_probe.py --help
venv/bin/python export/youtu_ncnn_decoder_layer_parity.py --help

venv/bin/python export/youtu_decoder_layer_probe.py \
  --layer 0 --trace --run-pnnx --pnnx venv/bin/pnnx
```

逐层图只用于定位动态轴、concat、RoPE 和 cache 差异，不属于最终发布资产。已确认工具版本完全一致时可以跳过批量逐层导出，但不能跳过最终大图 parity。

### 11.9 导出 40 层 decode 大图

```bash
venv/bin/python export/youtu_full_decoder_probe.py \
  --model assets/hf/Youtu-VL-4B-Instruct \
  --mode decode \
  --trace --run-pnnx --patch-param \
  --pnnx venv/bin/pnnx
```

主要产物：

```text
assets/youtu_text_export/youtu_decoder_full_manual_kv_sdpa_ncnn.ncnn.bin
assets/youtu_text_export/youtu_decoder_full_manual_kv_sdpa_ncnn.ncnn.patched.param
```

`--patch-param` 不是可选美化步骤：它修正 pnnx 图中 ncnn runtime 所需的 cache/concat 布局。原始 `.ncnn.param` 只用于诊断，runner 使用 patched param。

### 11.10 导出动态长度 prefill 大图

```bash
venv/bin/python export/youtu_full_decoder_probe.py \
  --model assets/hf/Youtu-VL-4B-Instruct \
  --mode prefill \
  --trace --run-pnnx --patch-param \
  --pnnx venv/bin/pnnx
```

以 `en_short` 为例，pnnx 先产生带 trace 长度的 `_s33.ncnn.bin`，patcher 再生成：

```text
youtu_decoder_full_prefill_manual_kv_sdpa_ncnn.dynamic.patched.param
```

这个 param 把固定 trace sequence 改成运行时动态 sequence。prefill 和 decode 权重内容相同，装配发布目录时应硬链接两个 bin，避免物理空间从约 16GB 变成约 32GB。

### 11.11 导出动态 SigLIP2 encoder 和 merger

```bash
venv/bin/python export/youtu_vl_vision_dynamic_export.py \
  --model assets/hf/Youtu-VL-4B-Instruct \
  --input-npz assets/youtu_vl_test/vision_embeds_smoke/coco_cats_describe.npz \
  --trace --run-pnnx --patch-param \
  --pnnx venv/bin/pnnx
```

正式产物是：

```text
youtu_vl_siglip2_encoder_dynamic.ncnn.bin
youtu_vl_siglip2_encoder_dynamic.ncnn.dynamic.patched.param
youtu_vl_post_merger_dynamic.ncnn.bin
youtu_vl_post_merger_dynamic.ncnn.dynamic.patched.param
```

trace 时虽然使用 432 个 patch，但 patched 图的 patch sequence 是动态的。图片网格相关的 window index、attention mask 和 RoPE 由 C++ runtime 计算。vision 图必须保持 FP32；当前实现关闭 fp16/bf16 计算，避免 attention QK 分数溢出为 NaN。

### 11.12 导出 FP16 权重

四个正式导出器都支持 `--precision fp16`，默认写入 `assets/youtu_text_export/fp16/` 或 `assets/youtu_vl_export/fp16/`。FP16 只改变 ncnn 权重存储；runner 当前继续使用 FP32 激活、KV cache 和算术，vision 也强制 FP32 计算。

decoder/prefill 可以直接复用上面的 FP32 TorchScript，避免再次写入约 16GB trace：

```bash
venv/bin/python export/youtu_full_decoder_probe.py \
  --mode decode --precision fp16 --run-pnnx --patch-param \
  --torchscript assets/youtu_text_export/youtu_decoder_full_manual_kv_sdpa_ncnn.pt \
  --pnnx venv/bin/pnnx

venv/bin/python export/youtu_full_decoder_probe.py \
  --mode prefill --precision fp16 --run-pnnx --patch-param \
  --torchscript assets/youtu_text_export/youtu_decoder_full_prefill_manual_kv_sdpa_ncnn_s33.pt \
  --pnnx venv/bin/pnnx
```

其余命令只需在原命令中加入 `--precision fp16`。运行时使用 `--precision fp16`；FP16 应装入独立 release 目录，不与 FP32 文件混放。

### 11.13 装配发布目录

创建目录：

```bash
mkdir -p release/youtu-vl-ncnn-fp32/models/text
mkdir -p release/youtu-vl-ncnn-fp32/models/vision
mkdir -p release/youtu-vl-ncnn-fp32/tokenizer
```

把上面通过 parity 的 `.param/.bin` 按 `release/youtu-vl-ncnn-fp32/ASSET_MANIFEST.json` 中的文件名复制进去。特别注意：

- `youtu_embed_tokens.ncnn.*` 在发布目录使用 `youtu_embed_tokens_fp32.ncnn.*` 名称；
- prefill 的动态 param 与 trace 产生的 `_s33.ncnn.bin` 配套；
- embed/lm_head bin 内容相同；decode/prefill bin 内容相同；
- tokenizer 从 `assets/hf/Youtu-VL-4B-Instruct/tokenizer.json` 复制；
- 同时保留上游模型许可证 `licenses/Youtu-VL-LICENSE.txt`。

在支持硬链接的文件系统上，可以用：

```bash
ln release/youtu-vl-ncnn-fp32/models/text/youtu_embed_tokens_fp32.ncnn.bin \
   release/youtu-vl-ncnn-fp32/models/text/youtu_lm_head.ncnn.bin

ln release/youtu-vl-ncnn-fp32/models/text/youtu_decoder_full_manual_kv_sdpa_ncnn.ncnn.bin \
   release/youtu-vl-ncnn-fp32/models/text/youtu_decoder_full_prefill_manual_kv_sdpa_ncnn_s33.ncnn.bin
```

如果目标文件已经存在，先确认 SHA-256 相同再替换；不要仅凭“理论上 tied”覆盖文件。最终逐项计算字节数和 SHA-256，更新 `ASSET_MANIFEST.json`。

### 11.14 按层级验证，而不是直接看最终文字

建议按以下顺序验收：

```text
embed parity
  -> final norm parity
  -> lm_head parity
  -> full decoder decode parity
  -> dynamic prefill parity（多种 seq 长度）
  -> vision encoder/merger parity（多种 patch 长度）
  -> text-only 多 token parity
  -> image-to-text 多样本完整 token parity
```

动态 prefill smoke：

```bash
venv/bin/python export/youtu_dynamic_prefill_smoke.py \
  --lengths 1,2,3,8,16,33 \
  --compare-lengths 2,3
```

最终图文验收：

```bash
venv/bin/python export/youtu_vl_e2e_token_parity.py \
  --only coco_cats:describe \
  --only coco_cats:count \
  --only synthetic_receipt:read_text \
  --max-new-tokens 8
```

不传 `--only` 会运行 manifest 中全部组合。完成标准不是“回答意思接近”，而是 PyTorch processor 与 C++ prompt IDs 相同，并且 greedy generated IDs 从第一个 token 到 EOS/指定长度完全一致。

### 11.15 常见构建失败

- **pnnx 被 OOM 杀死**：拆成 trace 和 pnnx 两次执行，关闭其他大进程，增加内存/交换空间；不要并行转换 decoder 和 lm_head。
- **找不到 NPZ key**：重新生成 reference，并确认文本命令带 `--capture-decoder-io`。
- **后层误差逐渐增加**：先看首个异常层、top-k 和 argmax，不要简单放宽全局阈值掩盖布局错误。
- **固定长度可以运行，换长度失败**：确认 runner 加载 `.dynamic.patched.param`，不是原始 pnnx param。
- **vision 输出 NaN**：动态 vision 导出器固定使用 FP32；同时确认 C++ runner 没有开启 vision fp16/bf16 storage/arithmetic。
- **发布目录变成约 39GB**：硬链接被复制工具展开；重新建立 tied 权重和 prefill/decode 的硬链接。

## 12. 技术难题和解决办法

这一节记录项目推进过程中真正拖慢进度的难点。它们大多不是“写一个函数”能解决的问题，而是模型结构、转换工具、动态 shape、数值稳定和工程发布互相牵连后的结果。

### 12.1 不知道 ncnn 错在哪里：先建立 PyTorch 尺子

最开始直接看最终文本没有意义。模型如果输出不同，可能是 tokenizer、embedding、某一层 attention、KV cache、lm_head 或图像预处理任何一步出了问题。

解决办法是先让 PyTorch 产出可复现的中间数据：

```text
prompt ids
embedding
每层 decoder 输入/输出
每层 present key/value
final hidden state
logits
generated token ids
vision hidden states
```

然后 ncnn 每转换一个小图，就拿同一份输入和 PyTorch 对比。这样问题会从“最终答案不一样”缩小成“第 23 层 cache 的 key layout 开始不一样”，调试效率完全不同。

### 12.2 pnnx 可以导出文件，但不代表语义正确

pnnx 成功退出只说明它把 TorchScript 图翻译成了 ncnn param/bin。实际遇到过的情况包括：

- shape 被固定成 trace 样本长度；
- attention mask 或 RoPE 常量被折叠；
- concat/split 轴在动态长度下不符合运行期输入；
- 大图导出成功，但后层误差累计到影响 argmax。

解决办法是把导出拆成可验证边界：先 `embed_tokens`、`final_norm`、`lm_head`，再单层 decoder，最后才做 40 层 decoder。每一步都配 parity 脚本，而不是相信文件存在。

### 12.3 单层能过，40 层不一定能过

layer 0 通过后，直接推广到 0-40 时曾在 layer 23、34、39 等后层出现阈值失败。这类问题很容易被误判成“浮点误差正常变大”。

实际处理方式是：

1. 先看第一个失败层，而不是最后一层。
2. 同时比较 `max_abs`、`mean_abs`、top-k 和最终 argmax。
3. 对 cache、RoPE、mask、残差输出分别定位。
4. 只有确认 argmax 不变且误差来源合理时，才调整阈值。

因此阈值从较严放宽到更合理的范围只是验收策略变化，不是修 bug 的主要手段。

### 12.4 逐层 runner 正确，但性能不够

早期 C++ runner 为了调试方便，会逐层加载 40 个 decoder 子图。这条路数值上容易定位问题，但推理时需要频繁创建 extractor、搬运中间 tensor，速度和代码复杂度都不适合发布。

解决办法是参考 ncnn_llm 的思路，把语言模型整理成“单个 40 层 decoder 大图”：

```text
hidden states + position + attention mask + KV cache
    -> 40 层 decoder ncnn graph
    -> next hidden states + updated KV cache
```

这样 C++ 只负责生成循环和 cache 管理，ncnn 一次执行完整 decoder 计算。

### 12.5 固定长度 prefill 不能满足真实输入

最初用固定 `s33` prefill 图可以验证转换路径，但真实 prompt 长度会随着问题、图片 token 数、OCR 文本长度变化。为 `s64/s128/s256` 准备多个 bucket 可以运行，但会浪费内存，也不够接近 ncnn_llm 的使用方式。

解决办法是保留一个动态 prefill param：trace 仍使用一个代表长度生成权重文件，但通过 `--patch-param` 修补 sequence 相关维度，让同一套 prefill 权重支持运行时长度。C++ runner 只需把本次 prompt 的实际长度、mask 和 position 传进去。

### 12.6 KV cache 的布局必须和 ncnn 图完全一致

KV cache 是最容易“看起来差不多，实际全错”的部分。PyTorch 内部 layout、ncnn blob layout、head 维度、sequence 维度和 concat 方向只要有一个不一致，短样本可能还能生成相同第一个 token，后续就会漂移。

解决办法是把 cache 作为显式输入/输出，不在 C++ 里猜测内部状态：

```text
past_k / past_v -> decoder graph -> present_k / present_v
```

runner 每步只保存 ncnn 图输出的 present cache，再作为下一步输入。parity 也同时比较 hidden state 和每层 cache，避免只盯 logits。

### 12.7 图像侧比文本侧更动态

Youtu-VL 的图片不是简单 resize 成固定张量就结束。图片会被切成 patch，还要计算 window 顺序、padding mask、spatial_shapes、RoPE 位置，以及最终注入多少 image token。

早期用 NPZ 把 PyTorch vision embedding 直接喂给文本模型，能快速验证文本侧；但这不是完整 C++ 推理。后续又做过固定 patch 长度 vision 图，但它会锁死图片尺寸。

最终方案是：

- C++ 负责图片解码、resize、patch flatten、mask、spatial_shapes 和 image token 数量；
- ncnn vision 图只负责高成本的 SigLIP2 encoder 和 merger；
- vision param 修成动态 patch 长度；
- 端到端 parity 比较完整 prompt IDs 和 generated IDs。

这让 runner 不再依赖 `vision-npz`，可以直接从图片推理。

### 12.8 vision FP16 容易 NaN

文本 FP16 权重存储相对稳定，但 vision attention 的 QK 分数在低精度路径上更容易溢出。只为了减小文件而打开 vision fp16/bf16 计算，会把问题变成很难定位的 NaN 或 token 偏移。

因此当前 FP16 策略是保守的：

- ncnn 权重用 FP16 存储，减少磁盘体积；
- activation、KV cache 和算术仍使用 FP32；
- vision 显式禁用 fp16/bf16 storage/arithmetic；
- 所有 FP16 资产重新做 token parity，而不是假设 FP32 通过即可。

这不是最终量化方案，但它是一个可控的中间台阶。

### 12.9 tokenizer 不能依赖 Python

如果 runner 仍需要 Python tokenizer，就不算真正的 C++ 推理工具。Youtu-VL 使用的 tokenizer 规则、特殊 token、chat template 和图像占位符都必须在 C++ 中复现。

解决办法是提取 `tokenizer.json`，在 C++ 中实现当前项目需要的 BPE 编码、特殊 token 处理和 decode。验收时不只比较生成 token，也比较 PyTorch processor 与 C++ 拼出的 prompt IDs。prompt IDs 一旦不同，后面的模型输出没有比较意义。

### 12.10 大文件发布需要按“物理体积”管理

项目中间资产一度达到约 173GB。最终 FP32 发布包如果不处理硬链接，也可能从约 20GB 膨胀到约 39GB，因为 embed/lm_head、decode/prefill 两组权重内容重复。

解决办法是：

- Git 只提交源码、manifest、文档和小测试资产；
- 大模型文件放 GitHub Release 或外部对象存储；
- `ASSET_MANIFEST.json` 记录文件名、大小和 SHA-256；
- tied 权重和 decode/prefill 权重确认 hash 相同后用硬链接共享；
- 清理 `.pt/.pnnx.onnx/.pnnx.bin` 等转换中间文件。

### 12.11 工程结构从“探针集合”收敛为“发布工具”

早期脚本很多，每个脚本都服务于某次调查：blob probe、manual prefill、fixed vision、逐层 pipeline 等。它们对调试很有用，但对新读者和发布版本会造成噪音。

解决办法是保留正式路径所需的脚本，并把 C++ runner 从单文件拆成模块：

```text
CLI 参数解析
路径发现
tokenizer
vision 预处理
ncnn 模型加载
generation loop
公共 tensor/NPZ 工具
```

这样报告、README、CMake 和代码结构能对应起来：用户知道该运行哪些脚本，维护者也能知道历史调试入口为什么被移除。

## 13. CMake 和依赖设计

### 13.1 默认源码 ncnn

默认 preset 使用：

```text
third_party/ncnn
```

submodule 固定 commit 可以避免上游更新突然改变算子行为。

### 13.2 系统 ncnn

已经安装 ncnn package 时可以使用：

```bash
cmake --preset system-ncnn \
  -Dncnn_DIR=/path/to/ncnn/lib/cmake/ncnn \
  -DYOUTU_STB_IMAGE_INCLUDE_DIR=/path/to/ncnn/src
```

### 13.3 C++ 依赖

正式 runner 直接依赖：

- ncnn；
- zlib，用于历史 NPZ debug；
- stb_image，来自 ncnn submodule；
- C++17 标准库。

正式推理不依赖 Python、PyTorch、Transformers、OpenCV 或 Pillow。

## 14. 发布资产为什么仍有约 20GB

当前发布集是 FP32 验证模型，主要体积来自：

| 部分 | 大约物理体积 |
| --- | ---: |
| 40 层 decoder 权重 | 15.5 GiB |
| tied embed/lm_head | 2.7 GiB |
| SigLIP2 encoder | 1.5 GiB |
| merger + tokenizer + 其他 | 约 0.2 GiB |

prefill/decode 和 embed/lm_head 分别通过硬链接共享，因此本地物理占用约 20GB；不保留硬链接的打包工具可能把逻辑体积扩展到约 39GB。

FP16 权重存储已经支持，激活、KV cache 和算术仍保持 FP32，以优先保证数值稳定和 token 一致性。

## 15. 当前已知限制

1. GitHub 仓库尚未上传约 20GB 的运行资产，普通用户目前不能仅靠 clone 直接推理。
2. 已做多个代表样本的连续 token 对齐，但完整 manifest 的长回答/EOS 对齐尚未全部完成。
3. Linux/Windows 已通过编译和 CTest，但完整 FP32 模型真实推理目前主要在 macOS ARM64 验证。
4. 当前只实现 greedy decode，没有 temperature、top-k、top-p 等采样策略。
5. 当前正式入口主要面向单图片 + 单轮 prompt，不是完整聊天服务框架。
6. FP32 模型体积和内存占用很大，尚未达到普通端侧设备的实用标准。
7. runner 已拆成独立编译模块，但接口仍面向当前可执行文件，不是稳定的对外 C++ SDK；后续可进一步整理成可安装静态库。
8. 历史 `--fixed-vision-graph`、NPZ parity 和逐层调试入口仍保留在代码/脚本中，但对应大资产不属于发布包，需要重新导出后才能使用。
9. 项目自身开源许可证仍需最终确定；第三方许可已单独列出。

## 16. 常见问题

### 16.1 为什么模型文件不放进 Git

GitHub 普通 Git 对单文件大小有限制，而且完整模型约 20GB。正确方式是 GitHub Release、对象存储或模型托管平台，源码仓库只保存 manifest 和校验值。

### 16.2 为什么不直接导出一个“图片到文本”的超级大图

tokenizer、图片解码、动态网格、生成循环和不断增长的 KV cache 都不适合全部塞入静态神经网络图。让 C++ 负责控制流，让 ncnn 负责高成本矩阵计算，更容易调试和维护。

### 16.3 为什么最终标准是 token 相同，而不是浮点完全相同

不同框架、不同 SIMD、不同算子融合会产生微小浮点差异。只要这些差异不改变每一步 argmax，greedy 生成文本就完全一致。当然，项目仍会监控中间误差，避免“偶然选中相同 token”。

### 16.4 为什么 vision 要在 C++ 计算 mask 和 RoPE

这些 tensor 取决于运行时图片 patch 网格。把它们 trace 成常量会锁死图片尺寸；保留复杂动态 index 又可能无法被 pnnx/ncnn 稳定转换。因此 C++ 计算动态结构是目前最可靠的折中。

### 16.5 为什么 ncnn_llm 没有作为 submodule

本项目参考了 ncnn_llm 的单 decoder、KV cache 和 runtime 组织思路，但正式代码不链接它。把纯参考仓库设为强制 submodule 会增加 clone 和版本维护成本，因此只固定真正的构建依赖 ncnn。

### 16.6 出现 `model file not found` 怎么办

检查：

```text
release/youtu-vl-ncnn-fp32/models/text/
release/youtu-vl-ncnn-fp32/models/vision/
release/youtu-vl-ncnn-fp32/tokenizer/tokenizer.json
```

独立运行时设置 `YOUTU_VL_ROOT` 或传 `--root`。

### 16.7 为什么 parity 脚本提示 HF 模型不存在

发布清理删除了原始 HF 权重。运行 PyTorch reference/parity 前，需要重新下载到：

```text
assets/hf/Youtu-VL-4B-Instruct/
```

## 17. 后续工作

按验收价值排序：

1. 上传 FP32 运行资产并提供可断点续传的下载方式。
2. 跑完全部 manifest 样本的 16/32 token 或 EOS 对齐。
3. 在 Linux x86_64 和 Windows x64 上下载完整模型做真实图文推理。
4. 拆分 C++ runner，增加更清晰的 library/API 边界。
5. 增加资产下载和 SHA-256 自动验证脚本。
6. 整理 GitHub Discussion 技术总结和性能数据。
7. 评估是否有可复用改动适合提交到 ncnn_llm。
