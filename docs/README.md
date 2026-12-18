# 研发文档导航

[JiT 同查询预算的缓存消融与阶段收尾](<记录 Records/研究记录 Research Record/2026-12-16 JiT 同查询预算的缓存消融.md>) · [JiT ImageNet FID 5K 对照](<记录 Records/运行记录 Run Record/2026-12-16 ImageNet JiT FID 准入.md>)

[非单调查询阶段收尾](<记录 Records/研究记录 Research Record/2026-12-15 非单调查询阶段收尾.md>) · [终点校准阶段研究记录](<记录 Records/研究记录 Research Record/2026-12-14 终点偏差与候选时间.md>) · [运行记录索引](<记录 Records/运行记录 Run Record/2026-12-14 终点估计与采样实验索引.md>) · [终点校准开发记录](<记录 Records/开发记录 Development Record/2026-12-14 终点时间校准实验实现.md>)

[MNIST 反解起点时间网格](<记录 Records/运行记录 Run Record/2026-12-14 MNIST 反解起点时间网格/README.md>) · [MNIST 长步数稳定性](<记录 Records/运行记录 Run Record/2026-12-14 MNIST 长步数稳定性/README.md>)

[MNIST 起点与预算](<记录 Records/运行记录 Run Record/2026-12-14 MNIST 起点与预算/README.md>) · [图像生成的噪声起点](<图像生成的噪声起点 文献调研 Literature Search.md>)

[固定与反解起点](<记录 Records/运行记录 Run Record/2026-12-13 固定与反解起点/README.md>) · [Euler 重新插值](<记录 Records/运行记录 Run Record/2026-12-13 Euler 重新插值/README.md>) · [终点监督低步数复测](<记录 Records/运行记录 Run Record/2026-12-13 终点监督低步数复测/README.md>) · [旧速度版低步数缓存与换时](<记录 Records/运行记录 Run Record/2026-12-13 低步数缓存与换时/README.md>) · [缓存文献与实现审计](<低步数采样与缓存 文献调研 Literature Search.md>)

[250 步配对与 KID 快筛](<记录 Records/运行记录 Run Record/2026-12-13 同步数校准与快速评测.md>)

当前研究方向为固定预算下学习非单调查询，本轮已收尾。先读[研究计划](<研究计划 Research Plan 研究流水线.md>)与[开发计划](<开发计划 Development Plan 研究流水线.md>)。下方保留 RPipe 宿主资料。

| 任务 | 入口 |
| --- | --- |
| 项目说明与使用 | [README.md](../README.md) |
| 仓库专用工作约定 | [REPO.md](../REPO.md) |
| 使用指南 | [使用指南 Usage Guide 研究流水线.md](<使用指南 Usage Guide 研究流水线.md>) |
| 开发记录 | [开发记录 Development Record](<记录 Records/开发记录 Development Record>) |
| 运行记录 | [运行记录 Run Record](<记录 Records/运行记录 Run Record>) |
| 研究记录 | [研究记录 Research Record](<记录 Records/研究记录 Research Record>) |
| 经验归档 | [CI按影响检查与证据复用（历史原文）](https://github.com/DreamSoul-AI/RPipe/blob/18809718388ed76f22ae40788ddd4dc74fb2bf80/docs/%E7%BB%8F%E9%AA%8C%20Learnings/workspace.md) |
| 通用调研 | [通用调研 General Search](#当前文档与记录入口) |
| 文献调研 | [文献调研 Literature Search](#当前文档与记录入口) |
| 代码架构设计 | [架构设计](<架构设计 Architecture Design 研究流水线.md>) |
| 代码结构设计 | [代码结构设计](<代码结构设计 Code Structure Design 研究流水线.md>) |
| 开发计划 | [开发计划](<开发计划 Development Plan 研究流水线.md>) |
| 研究计划 | [研究计划](<研究计划 Research Plan 研究流水线.md>) |
| 缺陷记录 | [缺陷记录](<缺陷记录 Bug Report 研究流水线.md>) |
| 开发与验证 | [包配置](../pyproject.toml) · [CLI](../src/rpipe/__main__.py) · [Study](../studies/) · [统一测试入口](../tests/run.py) · [单元测试工作流](../.github/workflows/unit-tests.yml) |

现行设计与计划从对应入口维护。历史开发、运行证据和研究素材按原有记录定位，保留实际日期、版本及证据来源。

此前经验从[固定历史归档](https://github.com/DreamSoul-AI/RPipe/blob/2241cb0f0020160cbdf96a7d761da72c1693ba3d/docs/%E7%BB%8F%E9%AA%8C%20Learnings/Experience.md)追溯，不作为当前待跟进队列。

开发与验证先区分流水线宿主改动和单个 Study，再由项目测试入口选择相应范围；日期记录保留运行环境和结果。


## 当前文档与记录入口

当前设计、计划、使用说明及各课题调研在本目录直接维护。按日记录归入 `记录 Records/`，分别沿开发、运行和研究记录定位。

- [nonmonotonic-flow-matching-巡检目标与执行前复述](<nonmonotonic-flow-matching-巡检目标与执行前复述.md>)
- [代码结构设计 Code Structure Design 研究流水线](<代码结构设计 Code Structure Design 研究流水线.md>)
- [低步数采样与缓存 文献调研 Literature Search](<低步数采样与缓存 文献调研 Literature Search.md>)
- [使用指南 Usage Guide 研究流水线](<使用指南 Usage Guide 研究流水线.md>)
- [图像生成的噪声起点 文献调研 Literature Search](<图像生成的噪声起点 文献调研 Literature Search.md>)
- [开发计划 Development Plan 研究流水线](<开发计划 Development Plan 研究流水线.md>)
- [架构设计 Architecture Design 研究流水线](<架构设计 Architecture Design 研究流水线.md>)
- [研究流水线 文献调研 Literature Review](<研究流水线 文献调研 Literature Review.md>)
- [研究流水线 通用调研 General Research](<研究流水线 通用调研 General Research.md>)
- [研究计划 Research Plan 研究流水线](<研究计划 Research Plan 研究流水线.md>)
- [缺陷记录 Bug Report 研究流水线](<缺陷记录 Bug Report 研究流水线.md>)
- [开发记录 Development Record](<记录 Records/开发记录 Development Record/>)
- [运行记录 Run Record](<记录 Records/运行记录 Run Record/>)
- [研究记录 Research Record](<记录 Records/研究记录 Research Record/>)
