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

```bibtex
@misc{youtu-vl-gui,
  title  = {{Youtu-VL-GUI}: A Compact {GUI}-Only Agent Toward High-Performance Computer Use},
  author = {{Youtu-VL-GUI Team}},
  url    = {https://arxiv.org/abs/2612.48633}
}
```
