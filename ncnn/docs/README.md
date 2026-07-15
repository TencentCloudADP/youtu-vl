# Documentation Guide

[简体中文](README.zh-CN.md) | English

Use this index to choose the shortest document for the task at hand.

| Goal | Document |
| --- | --- |
| Build and run the C++ application | [`../cpp/README.md`](../cpp/README.md) |
| Export FP32 or FP16 ncnn models | [`../export/README.md`](../export/README.md) |
| Understand the architecture and porting process | [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) |
| Check completed work and remaining acceptance items | [`COMPLETED_TASKS.md`](COMPLETED_TASKS.md) and [`../ROADMAP.md`](../ROADMAP.md) |
| Understand the original project requirements | [`PROJECT_TASK_DESCRIPTION.md`](PROJECT_TASK_DESCRIPTION.md) |
| Compare this runtime with ncnn_llm | [`NCNN_LLM_CODEBASE_REPORT.md`](NCNN_LLM_CODEBASE_REPORT.md) |

The root [`README.md`](../README.md) is the user-facing quick start. The technical report is intentionally comprehensive; contributors should use the focused C++ and export guides for day-to-day commands.

Model binaries are not tracked in Git. Release manifests describe filenames and hashes, while export intermediates remain under ignored `assets/` directories.
