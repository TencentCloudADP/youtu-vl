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
  <a href="#benchmarks">Results</a> &nbsp;·&nbsp;
  <a href="#how-it-works">Method</a> &nbsp;·&nbsp;
  <a href="#release">Release</a> &nbsp;·&nbsp;
  <a href="#citation">Cite</a>
</p>

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/desktop-preview.webp">
  <img src="assets/desktop-actions.webp" width="100%" alt="Youtu-VL-GUI and Freedive add a porthole in Blender, plot a dive profile in Calc, and assemble a presentation in Impress.">
</picture>

<p align="center">
  <strong>Youtu-VL-GUI × Freedive</strong> &nbsp;·&nbsp;
  <a href="assets/desktop-actions.webp">7 tasks, 22s</a>
</p>

<!-- <a href="https://TencentCloudADP.github.io/youtu-vl/">More demos</a> -->

<a id="-model-performance"></a>

## <img src="assets/icon-benchmarks.svg" width="32" align="absmiddle" alt="">Benchmarks

Youtu-VL-GUI activates **3B of its 35B parameters** per output token. It ranks first among the open-source models in our GUI-only comparison on these three benchmarks:

![MacAgentBench: 75.0% pass rate. MacArena: 89.6% pass rate. OSWorld 2.1: 56.1 points with partial credit.](assets/benchmark-highlights.svg)

On Windows Agent Arena, the pass rate rose from 61.0% for the base model to **67.5%**. The agent also completed **206 of 300** OfficeBench workflows and **458 of 642** WordEval edits.

### All eight benchmarks · Base vs. agent
We compared Qwen4-35B-A3B (**Base**) with Youtu-VL-GUI (**Agent**) without shell access or application APIs. Scores range from 0 to 100. Higher is better.

The agent improved on its base model by more than six percentage points on both macOS benchmarks and Windows Agent Arena. It also earned the highest GUI-only score in our CADWorld comparison of saved FreeCAD projects.

| Benchmark | Base | Agent |
| :--- | ---: | ---: |
| MacAgentBench | 67.0 | **75.0** |
| MacArena | 83.3 | **89.6** |
| Windows Agent Arena | 61.0 | **67.5** |
| OSWorld-Verified | 40.1 | **83.1** |
| OSWorld 2.1 | 23.5 | **56.1** |
| OfficeBench | 58.0 | **68.7** |
| WordEval | 63.4 | **71.3** |
| CADWorld | 3.0 | **11.0** |

- **Pass rates:** MacAgentBench and MacArena on macOS, Windows Agent Arena on Windows, and OfficeBench. WordEval uses a case-weighted pass rate.
- **Task scores:** On Ubuntu, OSWorld-Verified reports the mean grade and excludes tasks requiring Google Drive authorization. OSWorld 2.1 weights workflows equally and awards partial credit for completed subgoals. CADWorld reports an overall project score.

### Model size vs. GUI-only score · Six benchmarks
![GUI-only scores by total parameter count on MacAgentBench, MacArena, Windows Agent Arena, OSWorld 2.1, OfficeBench, and WordEval](assets/teaser.png)

Dashed lines trace the best scores achieved by open-source baselines up to each model size. Points marked † are from OSWorld 2.0 and do not count toward the OSWorld 2.1 comparison.

### What changes with shell access? · OSWorld
On OSWorld 2.1, Youtu-VL-GUI scored **56.1** using the GUI alone and **62.8** with shell access, a gain of **6.7 points**.

![GUI-only and hybrid OSWorld scores for eight models, with the gap between them](assets/intro_tool_gap.png)

Bars show GUI-only scores. Circles show hybrid scores. The gap is the hybrid score minus the GUI-only score, in percentage points. Results are for OSWorld 2.1 unless marked † (2.0).

<sub>Training included trajectories from MacAgentBench, OSWorld-Verified, and OSWorld 2.1.</sub>

<a id="-key-features"></a>

## <img src="assets/icon-method.svg" width="32" align="absmiddle" alt="">How it works

**Youtu-VL-GUI chooses the actions. Freedive carries them out.** The model can click a spreadsheet cell, enter a value, and press Enter in one turn. When it opens **Save As**, it asks for a fresh screenshot to check which field has focus before typing the filename.

**Long workflows.** At 200K input tokens, the agent drops earlier reasoning but keeps instructions and actions. This kept 107 of 108 OSWorld 2.1 workflows within the context budget. The agent earned at least half credit on 65 workflows.

### Training on corrections and partial progress
- **Supervised fine-tuning.** In sequences of up to 256K tokens, the model sees mistakes in context but learns from the corrections. For example, it learns to change a reminder from 10 a.m. to the requested 10 p.m. without imitating the original error.
- **Reinforcement learning on live desktops.** We score individual task requirements. Across 8,390 groups of attempts, partial credit distinguished attempts in **87.4%** of groups, compared with **34.6%** for pass/fail scoring.

<a id="-quickstart"></a>

## <img src="assets/icon-release.svg" width="32" align="absmiddle" alt="">Release

We plan to release the Youtu-VL-GUI model first, then publish the Freedive code in stages. The [Youtu-VL quickstart](../README.md#quickstart) covers the separate 4B vision-language model.

<a id="-citation"></a>

## <img src="assets/icon-citation.svg" width="32" align="absmiddle" alt="">Citation

```bibtex
@misc{youtu-vl-gui,
  title  = {{Youtu-VL-GUI}: A Compact {GUI}-Only Agent Toward High-Performance Computer Use},
  author = {{Youtu-VL-GUI Team}},
  url    = {https://github.com/TencentCloudADP/youtu-vl}
}
```

[Repository](../README.md) · [License](../LICENSE)
