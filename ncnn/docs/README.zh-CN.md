# 文档导航

简体中文 | [English](README.md)

根据当前任务选择最短的文档入口：

| 目标 | 文档 |
| --- | --- |
| 构建并运行 C++ 程序 | [`../cpp/README.zh-CN.md`](../cpp/README.zh-CN.md) |
| 导出 FP32 或 FP16 ncnn 模型 | [`../export/README.zh-CN.md`](../export/README.zh-CN.md) |
| 理解整体架构和完整移植过程 | [`TECHNICAL_REPORT.zh-CN.md`](TECHNICAL_REPORT.zh-CN.md) |
| 查看已完成工作与剩余验收项 | [`COMPLETED_TASKS.zh-CN.md`](COMPLETED_TASKS.zh-CN.md) 和 [`../ROADMAP.zh-CN.md`](../ROADMAP.zh-CN.md) |
| 查看项目原始任务要求 | [`PROJECT_TASK_DESCRIPTION.zh-CN.md`](PROJECT_TASK_DESCRIPTION.zh-CN.md) |
| 对照 ncnn_llm 的实现 | [`NCNN_LLM_CODEBASE_REPORT.zh-CN.md`](NCNN_LLM_CODEBASE_REPORT.zh-CN.md) |

根目录 [`README.zh-CN.md`](../README.zh-CN.md) 面向普通用户并提供快速开始。技术报告刻意保留完整背景；日常开发应优先查阅 C++ 和 export 的专项说明。

模型二进制不进入 Git。release manifest 记录发布文件名与哈希，导出中间文件保存在被忽略的 `assets/` 目录中。
