# 低步数采样与缓存的比较依据

2026-12-13 · [实验结果](<../运行记录 Run Record/2026-12-13 低步数缓存与换时/README.md>) · [研究计划](<../研究计划 Research Plan/研究计划 Research Plan 研究流水线.md>)

本轮围绕两个点名方法核对论文方法部分、作者仓库和具体推理逻辑。只审查所列模型，未穷尽缓存论文或复现作者的视频生成实验。

## 两类缓存分别复用了什么

- [TeaCache 论文第 3 节](https://arxiv.org/pdf/2411.19108#page=5)使用经时间嵌入调制的输入变化估计网络输出变化，拟合多项式修正比例。[作者 FLUX 实现](https://github.com/ali-vilab/TeaCache/blob/main/TeaCache4FLUX/teacache_flux.py#L99-L119)在首块归一化后测相对 L1 变化，累加映射后的差值。命中时把旧主干残差加回新输入，仍需处理输入与输出。论文适用视频，所核代码为图像版本。
- [EasyCache 公式 2–6](https://arxiv.org/pdf/2507.02860#page=4)由近期输出变化与输入变化的比值估计相对误差，累积到阈值再刷新。命中时在当前输入上加上缓存的输出减输入。[作者 Wan2.1 实现](https://github.com/H-EmbodVis/EasyCache/blob/main/EasyCache4Wan2.1/easycache_generate.py#L464-L502)和[缓存更新](https://github.com/H-EmbodVis/EasyCache/blob/main/EasyCache4Wan2.1/easycache_generate.py#L562-L583)分别处理条件与无条件分支。
- [ART](https://arxiv.org/pdf/2607.02137#page=22)控制时间分配，图像实验使用蒸馏后的网格。比较换时方法时需要同时对照强积分器与优化过的固定网格。此轮只实测简单移位网格和固定重启时间，未复现 ART。

## 仓库旧基线审计

[旧二维脚本](../../studies/synthetic_2d_bayes/run_zero_backprop_bayesian_calib.py#L174)的 EasyCache 名称下使用缓存速度之间的相对变化，TeaCache 名称下使用位置变化加时间间隔。两者均复用旧速度。旧结果只能作为自定义启发式对照。[SiT 脚本](../../studies/sit_imagenet256/benchmark_sit_bayes.py#L194)的时间嵌入差也缺少第一块输入调制及残差复用。历史记录保留原标签，不能从这些数值推断论文方法优劣。

[本轮二维适配](../../studies/synthetic_2d_bayes/low_nfe_ring.py)为径向 MLP 增加时间调制和主干残差，按冻结网络重新拟合 TeaCache 的四次映射。EasyCache 原速度版缓存速度减输入，[终点监督低步数复测](<../运行记录 Run Record/2026-12-13 终点监督低步数复测/README.md>)缓存预测终点减输入。二维模型无视频 token、CFG 或多层注意力开销，采用整个批次共用刷新决策。强制调用数的版本仅用于归因，独立阈值版本更接近原始机制。两者均不能替代原生 DiT 的质量与端到端耗时实测。
