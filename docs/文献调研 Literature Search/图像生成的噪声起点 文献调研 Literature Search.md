# 图像生成中的噪声起点与终点迭代

2026-12-14 · [MNIST 对照](<../运行记录 Run Record/2026-12-14 MNIST 起点与预算/README.md>) · [研究计划](<../研究计划 Research Plan/研究计划 Research Plan 研究流水线.md>)

本次针对四篇相关工作核对输入、更新规则和噪声来源，选择依据为机制相近及是否能检查公式或实现。以 arXiv 标识去重，未做引文量排名或穷尽检索。下文统一用 x₀ 表示噪声，x₁ 表示数据，部分原文方向相反。

## 当前状态反解与重新加噪

- Song、Meng、Ermon 的 [DDIM](https://arxiv.org/abs/2010.02502) 核对摘要和[作者实现 generalized_steps](https://github.com/ermongroup/ddim/blob/main/functions/denoising.py#L10-L32)。eta 为零时新随机项系数为零，剩余噪声来自当前网络输出。Salimans、Ho 的 [Progressive Distillation 附录 D](https://arxiv.org/pdf/2202.00512#page=14) 式 26–38 从当前状态与角速度恢复数据和噪声。两者都不能推出噪声向量始终等于最初抽样。角度路径与本文线性插值的系数也有区别。
- Song 等的 [Consistency Models](https://arxiv.org/abs/2303.01469) 核对摘要及[作者多步采样代码](https://github.com/openai/consistency_models/blob/main/cm/karras_diffusion.py#L613-L638)。每轮去噪后抽新噪声，系数依照噪声尺度计算。与本项目每步重抽的关系限于随机性来源，不能等同其训练目标或采样公式。

## 同一噪声的两种用法

Lin 等的 [Few-Step Generation via Data-Space Iteration](https://arxiv.org/pdf/2610.12102#page=3) 重点核对公式 3–7 和 [ImageNet 256 消融](https://arxiv.org/pdf/2610.12102#page=6)。作者让生成器同时接收上一轮预测、同一份初始噪声和迭代编号，直接预测下一张图像。其四轮蒸馏结果支持进一步研究固定噪声条件，但方法不构造中间流时间。本文固定组先做 (1−s)x₀+sŷ，再把混合图像和 s 送入同一个终点网络。模型看不到分离的噪声和旧预测。论文的迭代编号在固定总轮数时可对应剩余步数，未回答同一中间状态、不同剩余预算的选择。未复现其蒸馏。

## 项目判读

本仓 [SiT 对照](../../studies/sit_imagenet256/compare_progress.py)使用速度接口，[历史重启](../../studies/sit_imagenet256/benchmark_sota_baselines.py)在跳回时抽新噪声，前后还使用 AB2。它们无法隔离直接拟合 x₁ 时噪声起点的影响。新实验只用 [MNIST 终点网络](../../studies/mnist_origin/train.py) 同权重对照。

若模型输入时间为 t，预测为 y，线性反解给出 a=(x−ty)/(1−t)。重新插值到 s 与 Euler 等价。固定组在同一输入、同一预测下的下一状态减去 Euler，恰为 (1−s)(x₀−a)。把 s 调小时，初始噪声和局部反解噪声的差异会被放大。下轮保持同一中间状态，分别只变插值系数、只变模型时间、同时改变两者，才能定位哪个因素帮助了生成。这个分解只用于诊断，不增加默认采样策略的自由参数。
