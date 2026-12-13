# 三份冻结 Ring 主干的逐模型 T′ 校准

用同一校准流程为三份冻结的 X₁ 主干分别拟合 T′ 估计器。每份主干都有自己拟合的参数、验证集选中的训练轮次及分时刻读法。验收按各主干的原始终点预测作基线，检查该主干在留出数据上是否获得收益。

## 留出结果

| 冻结权重的训练种子 | 固定 T′=1 的时间 MAE | 各自校准后的时间 MAE | 六个时刻合并终点误差的降幅 | 当前时间为 0.50 时的降幅 |
| --- | ---: | ---: | ---: | ---: |
| 112100 | 0.08824 | 0.03663 | 1.87% | 74.31% |
| 112101 | 0.07971 | 0.03758 | 1.87% | 75.12% |
| 112102 | 0.08012 | 0.03319 | 2.10% | 69.61% |

三份权重使用同样的冻结主干结构和 Ring 配对参考，每份分别生成自己的 Euler 状态。拟合用噪声种子 163100–163107，验证用 163108–163109，测试用 163120–163127。相同种子的起点在不同主干和对照方法之间配对。每份主干有 3,072 个测试起点，每条轨迹取六个时刻，共 18,432 条状态。T′ 的时间误差以受限连续 Oracle 为参考。主指标是六个时刻的配对终点平方误差，三个主干的八种子配对 95% 区间均低于零。

[逐时刻结果](summary.csv)包含 T′=1、只按时间、MLE 后验、校准后读法和离线 Oracle。[逐批结果](paired.csv)按噪声种子保留实际配对差。[记录](meta.json)保存了权重哈希和每个主干独立选定的参数。第一份权重的结果与[上一轮复验](<../2026-12-14 T-prime 最大似然多分布复验/README.md>)逐项相同，其余两份为本轮新增证据。三个权重都属于单环，以上结果验证了逐主干校准在这里可复现。下一步落点与整条轨迹生成质量属于不同的验收项。

## 复跑

[运行入口](../../../studies/synthetic_2d_bayes/timeprime_mle_benchmark.py)。Windows CPU 两个 Torch 线程，脚本计时约 3.6 秒。使用未存在的输出目录。

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
python studies/synthetic_2d_bayes/timeprime_mle_benchmark.py '.tmp/timeprime-per-model' --readout-check `
  --ring-checkpoints .tmp/x1-low-v1/field.pt .tmp/x1-low-v2/field.pt .tmp/x1-low-v3/field.pt
```
