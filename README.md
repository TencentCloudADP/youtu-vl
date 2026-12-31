<a id="youtu-vl-gui"></a>

<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/youtu-vl-gui-logo-dark.png">
    <img src="assets/youtu-vl-gui-logo.png" width="100%" alt="Youtu-VL-GUI">
  </picture>
</h1>

<p align="center">
  <strong>A GUI-only desktop agent</strong><br>
  One model operates macOS, Windows, and Ubuntu using only screenshots, a mouse, and a keyboard.
</p>

<p align="center">
  <a href="https://tencentcloudadp.github.io/youtu-vl/">Project Page</a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2612.48633">Paper</a> &nbsp;·&nbsp;
  <a href="#gui-results">Results</a> &nbsp;·&nbsp;
  <a href="#gui-method">Method</a> &nbsp;·&nbsp;
  <a href="#gui-release">Release</a> &nbsp;·&nbsp;
  <a href="#gui-citation">Cite</a>
</p>

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/desktop-preview.webp">
  <img src="assets/desktop-actions.webp" width="100%" alt="Youtu-VL-GUI and Freedive add a porthole in Blender, plot a dive profile in Calc, and assemble a presentation in Impress.">
</picture>

<p align="center">
  <strong>Youtu-VL-GUI × Freedive</strong> &nbsp;·&nbsp;
  <a href="assets/desktop-actions.webp">7 tasks, 22s</a>
</p>

<a id="gui-results"></a>

## <img src="assets/icon-benchmarks.svg" width="32" align="absmiddle" alt="">Benchmarks

Youtu-VL-GUI activates **3B of its 35B parameters** per output token. It ranks first among the open-source models in our GUI-only comparison on these three benchmarks:

![MacAgentBench: 75.0% pass rate. MacArena: 89.6% pass rate. OSWorld 2.1: 56.1 points with partial credit.](assets/benchmark-highlights.svg)

On Windows Agent Arena, the pass rate rose from 61.0% for the base model to **67.5%**. The agent also completed **206 of 300** OfficeBench workflows and **458 of 642** WordEval edits.

### Model size vs. GUI-only score · Six benchmarks
![GUI-only scores by total parameter count on MacAgentBench, MacArena, Windows Agent Arena, OSWorld 2.1, OfficeBench, and WordEval](assets/teaser.png)

Dashed lines trace the best scores achieved by open-source baselines up to each model size. Points marked † are from OSWorld 2.0 and do not count toward the OSWorld 2.1 comparison.

### GUI-only desktop results

All five models used screenshots, a mouse, and a keyboard, with no access to a shell or application APIs.

![GUI-only results for five models. Youtu-VL-GUI scored 83.1 on OSWorld-Verified, 56.1 on OSWorld 2.1, 67.5 on Windows Agent Arena, and 75.0 on MacAgentBench.](assets/gui-only-results.svg)

Scores are out of 100. **Bold** marks the highest score in each column. OSWorld 2.1 awards partial credit (PG) for completed subgoals.

A [public evaluation](https://github.com/xlang-ai/OSWorld/issues/591) reported 84.7 for GLM-5.3-Flash on OSWorld-Verified. We measured the other 19 scores.

<details>
<summary>View scores as text</summary>

<table>
  <thead>
    <tr>
      <th scope="col" align="left">Model<br><sub>Total / active parameters</sub></th>
      <th scope="col" align="center">OSWorld-Verified<br><sub>Ubuntu</sub></th>
      <th scope="col" align="center">OSWorld 2.1<br><sub>Ubuntu · PG</sub></th>
      <th scope="col" align="center">WAA<br><sub>Windows Agent Arena</sub></th>
      <th scope="col" align="center">MacAgentBench<br><sub>macOS</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left"><strong>Youtu-VL-GUI</strong><br><sub>35B / 3B</sub></td>
      <td align="center">83.1</td>
      <td align="center"><strong>56.1</strong></td>
      <td align="center">67.5</td>
      <td align="center"><strong>75.0</strong></td>
    </tr>
    <tr>
      <td align="left">DeepSeek-V4.1-Flash-1214<br><sub>552B / 16B</sub></td>
      <td align="center">78.8</td>
      <td align="center">46.2</td>
      <td align="center"><strong>71.9</strong></td>
      <td align="center">69.8</td>
    </tr>
    <tr>
      <td align="left">Holo4-35B-A3B<br><sub>35B / 3B</sub></td>
      <td align="center">77.3</td>
      <td align="center">23.0</td>
      <td align="center">59.1</td>
      <td align="center">51.2</td>
    </tr>
    <tr>
      <td align="left">GLM-5.3-Flash<br><sub>320B / 18B</sub></td>
      <td align="center"><strong>84.7</strong></td>
      <td align="center">52.2</td>
      <td align="center">69.3</td>
      <td align="center">71.1</td>
    </tr>
    <tr>
      <td align="left">Qwen4-35B-A3B<br><sub>35B / 3B</sub></td>
      <td align="center">40.1</td>
      <td align="center">23.5</td>
      <td align="center">61.0</td>
      <td align="center">67.0</td>
    </tr>
  </tbody>
</table>

</details>

[Full comparison in Table 4](https://arxiv.org/pdf/2612.48633v1#page=16)

<sub>Training included trajectories from MacAgentBench, OSWorld-Verified, and OSWorld 2.1.</sub>

<a id="gui-method"></a>

## <img src="assets/icon-method.svg" width="32" align="absmiddle" alt="">How it works

<img src="assets/desktop-preview.webp" width="100%" alt="Youtu-VL-GUI, a desktop agent for macOS, Windows, and Ubuntu, shown with spreadsheet, Blender, and image editor windows.">

**Youtu-VL-GUI chooses the actions. Freedive carries them out.** The model can click a spreadsheet cell, enter a value, and press Enter in one turn. When it opens **Save As**, it asks for a fresh screenshot to check which field has focus before typing the filename.

**Long workflows.** At 200K input tokens, the agent drops earlier reasoning but keeps instructions and actions. This kept 107 of 108 OSWorld 2.1 workflows within the context budget. The agent earned at least half credit on 65 workflows.

### Training on corrections and partial progress
- **Supervised fine-tuning.** In sequences of up to 256K tokens, the model sees mistakes in context but learns from the corrections. For example, it learns to change a reminder from 10 a.m. to the requested 10 p.m. without imitating the original error.
- **Reinforcement learning on live desktops.** We score individual task requirements. Across 8,390 groups of attempts, partial credit distinguished attempts in **87.4%** of groups, compared with **34.6%** for pass/fail scoring.

<a id="gui-release"></a>

## <img src="assets/icon-release.svg" width="32" align="absmiddle" alt="">Release

We plan to release the Youtu-VL-GUI model first, then publish the Freedive code in stages.

<a id="gui-citation"></a>

## <img src="assets/icon-citation.svg" width="32" align="absmiddle" alt="">Citation

If you find our work useful in your research, please consider citing our paper:

```
@article{youtu-vl-gui,
  title={Youtu-VL-GUI: A Compact GUI-Only Agent Toward High-Performance Computer Use},
  author={{Youtu-VL-GUI Team}},
  year={2026},
  eprint={2612.48633},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2612.48633},
}
```

---

<a id="youtu-vl"></a>

<div align="center">

# <img src="assets/youtu-vl-logo.png" alt="Youtu-VL Logo" height="100px">

[📃 License](LICENSE) • [💻 Code](https://github.com/TencentCloudADP/youtu-vl) • [📑 Technical Report](https://arxiv.org/abs/2601.19798) • [📊 Benchmarks](#vl-benchmarks) • [🚀 Getting Started](#quickstart) • [🤗 Models](https://huggingface.co/collections/tencent/youtu) • [🖥️ Youtu-VL-GUI](#youtu-vl-gui)
</div>

## 🎯 Introduction

**Youtu-VL** is a lightweight yet robust Vision-Language Model (VLM) built on the Youtu-LLM with 4B parameters. It pioneers Vision-Language Unified Autoregressive Supervision (VLUAS), which markedly strengthens visual perception and multimodal understanding. This enables a standard VLM to perform vision-centric tasks without task-specific additions. Across benchmarks, Youtu-VL stands out for its versatility, achieving competitive results on both vision-centric and general multimodal tasks.

## ✨ Key Features

  - **Comprehensive Vision-Centric Capabilities**: The model demonstrates strong, broad proficiency across classic vision-centric tasks, delivering competitive performance in visual grounding, image classification, object detection, referring segmentation, semantic segmentation, depth estimation, object counting, and human pose estimation.

  - **Promising Performance with High Efficiency**: Despite its compact 4B-parameter architecture, the model achieves competitive results across a wide range of general multimodal tasks, including general visual question answering (VQA), multimodal reasoning and mathematics, optical character recognition (OCR), multi-image and real-world understanding, hallucination evaluation, and GUI agent tasks.

  <p align="center">
      <img src="assets/youtu-vl-overview.png" width="90%"/>
  <p>

## 🤗 Model Download

| Model Name  | Description | Download |
| ----------- | ----------- |-----------
| Youtu-VL-4B-Instruct | Visual language model of Youtu-LLM | 🤗 [Model](https://huggingface.co/tencent/Youtu-VL-4B-Instruct)|
| Youtu-VL-4B-Instruct-GGUF | Visual language model of Youtu-LLM, in GGUF format | 🤗 [Model](https://huggingface.co/tencent/Youtu-VL-4B-Instruct-GGUF)|

## 🧠 Model Architecture Highlights

  - **Vision–Language Unified Autoregressive Supervision (VLUAS)**: Youtu-VL is built on the VLUAS paradigm to mitigate the text-dominant optimization bias in conventional VLMs, where visual signals are treated as passive conditions and fine-grained details are often dropped. Rather than using vision features only as inputs, Youtu-VL expands the text lexicon into a unified multimodal vocabulary through a learned visual codebook, turning visual signals into autoregressive supervision targets. Jointly reconstructing visual tokens and text explicitly preserves dense visual information while strengthening multimodal semantic understanding.

  - **Vision-Centric Prediction with a Standard Architecture (no task-specific modules)**: Youtu-VL treats image and text tokens with equivalent autoregressive status, empowering it to perform vision-centric tasks for both dense vision prediction (e.g., segmentation, depth) and text-based prediction (e.g., grounding, detection) within a standard VLM architecture, eliminating the need for task-specific additions. This design yields a versitile general-purpose VLM, allowing a single model to flexibly accommodate a wide range of vision-centric and vsion-language requirements.

  <p align="center">
      <img src="assets/architecture.png" width="90%"/>
  <p>

<a id="vl-benchmarks"></a>
## 🏆 Model Performance

### Vision-Centric Tasks

  <p align="center">
      <img src="assets/vision-centric-performance.png" width="90%"/>
  <p>


### General Multimodal Tasks


  <p align="center">
      <img src="assets/general-multimodal-performance.png" width="90%"/>
  <p>


<a id="quickstart"></a>
## 🚀 Quickstart

### Using Transformers to Chat

Ensure your Python environment has the `transformers` library installed and that the version meets the requirements.

```bash
pip install "transformers>=4.56.0,<=4.57.1" torch accelerate pillow torchvision git+https://github.com/lucasb-eyer/pydensecrf.git opencv-python-headless
```

The snippet below shows how to interact with the chat model using `transformers`:

```python
from transformers import AutoProcessor, AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "tencent/Youtu-VL-4B-Instruct", attn_implementation="flash_attention_2", torch_dtype="auto", device_map="cuda", trust_remote_code=True
).eval()

processor = AutoProcessor.from_pretrained(
    "tencent/Youtu-VL-4B-Instruct", use_fast=True, trust_remote_code=True
)

img_path = "./assets/logo.png"
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": img_path},
            {"type": "text",  "text": "Describe the image"},
        ],
    }
]

inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt"
).to(model.device)

generated_ids = model.generate(
    **inputs,
    temperature=0.1,
    top_p=0.001,
    repetition_penalty=1.05,
    do_sample=True,
    max_new_tokens=32768,
    img_input=img_path,
)

generated_ids_trimmed = [
    out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
outputs = processor.batch_decode(
    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
)
generated_text = outputs[0]
print(f"Youtu-VL output:\n{generated_text}")
```

### Demo for VL and CV tasks

A simple demo for quick start, including VL and CV tasks.

```bash
cd demo
python demo.py
```

```bash
cd demo
jupyter notebook demo.ipynb
```

The core part of this demo is three lines below:

```python
model_path = "tencent/Youtu-VL-4B-Instruct"
youtu_vl = YoutuVL(model_path)
response = youtu_vl(prompt, img_path, seg_mode=seg_mode)
```
### Qualitative Results
* **Task: Grounding**
    > **Prompt:** Please provide the bounding box coordinate of the region this sentence describes: a black and white cat sitting on the edge of the bathtub
    >
    > <img src="https://cdn-uploads.huggingface.co/production/uploads/656312995475849b82c38bc4/349v2vYasfz4GtF_T_D09.png" width="300px">

* **Task: Object Detection**
    > **Prompt:** Detect all objects in the provided image.
    >
    > <img src="https://cdn-uploads.huggingface.co/production/uploads/656312995475849b82c38bc4/rUJ6PzIjGJWwK4e9owPlY.png" width="300px">

* **Task: Referring Segmentation**
    > **Prompt:** Can you segment "hotdog on left" in this image?
    >
    > <img src="https://cdn-uploads.huggingface.co/production/uploads/656312995475849b82c38bc4/K-5UG6HSLb28UFGx2pdPX.png" width="300px">

For more examples, please refer to paper and Jupyter notebooks.


### Using Llama.cpp to Chat

This guide will help you quickly deploy and invoke the **Youtu-VL-4B-Instruct-GGUF** model. 

```bash
llama-server -hf tencent/Youtu-VL-4B-Instruct-GGUF:Q8_0  \
  --port 8080 \
  --image-max-tokens 2048 \
  --temp 0.1 \
  --top-p 0.001 \
  --repeat-penalty 1.05 \
  -n 12280 \
  --host 0.0.0.0
```

## TODO List

- [ ] Release evaluation codes


## 🎉 Citation

If you find our work useful in your research, please consider citing our paper:

```
@article{youtu-vl,
  title={Youtu-VL: Unleashing Visual Potential via Unified Vision-Language Supervision},
  author={Tencent Youtu Lab},
  year={2026},
  eprint={2601.19798},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2601.19798}, 
}

@article{youtu-llm,
  title={Youtu-LLM: Unlocking the Native Agentic Potential for Lightweight Large Language Models},
  author={Tencent Youtu Lab},
  year={2025},
  eprint={2512.24618},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2512.24618}, 
}
```
