# T′ 在六个二维数据集与 MNIST 上的参考图

## 六个二维数据集的概率曲线

![六个二维数据集的 T′ 概率曲线](six_datasets.png)

灰色为 Oracle 的候选时间密度，绿色为已训练模型给出的密度。「No match」占用独立概率，未画在时间轴上。每格从原留出记录选一个真实模型的多解输出，有覆盖全部分支的案例时优先采用。图标题中的无匹配比例按该数据集全部测试观测汇总。六个案例展示时间分支可能被学到或漏掉，覆盖率查原表。 [概率实验及覆盖率](<../2026-12-14 T-prime 当前状态概率曲线/README.md>) · [原始曲线与校验值](<../2026-12-14 原始运行产物归档.md#artifact-48>)

## MNIST 已知配对的参考曲线

![同一张数字、固定噪声、三次模型输出与最接近的参考图](mnist_plain_example.png)

用同一份噪声和同一个数字 2，分别混入 25%、50%、87.5% 的真图再各查询一次。以中间一列为例，最像模型输出的参考图由 92.1% 的真图和 7.9% 的固定噪声混成，但两张图仍相差参考线全长的 21.1%。三列的最近距离分别是 28.6%、21.1%、17.8%，全部高于 2% 容差。该图复用测试图像索引 3474、训练种子 143100 和下文相同的配对划分。图像显示裁剪到 [−1,1]，距离用原始输出算。

查阅仓库的 MNIST 运行记录、本地 MNIST 实验目录和共享模型入口，只找到同一小模型三次独立训练的终点权重。缺少已知更强、直接预测 X₁ 且能用同一图像预处理和配对协议复跑的权重，所以尚无强模型对照。 [既有 MNIST 权重与训练说明](<../2026-12-14 MNIST 起点与预算/README.md#范围和复现>)

![同一个 MNIST 配对在三个输入时刻的 T′ 探查](mnist_examples.png)

给每张 MNIST 测试图像 X₁ 随机配一份高斯噪声 X₀，构造参考线 X(s)=(1−s)X₀+sX₁。把参考线上的 Xₜ 和查询时间 t 给冻结模型。对每个候选 T′，图中蓝线是当次模型输出到 X(T′) 的像素欧氏距离除以整条参考线的长度。蓝点是最近位置，绿带是沿用二维实验的 2% 容差。给定均匀时间先验，进入绿带的时间段可按时长归一化。直线下最多只有一段。一次也未进入时，Oracle 把全部概率分给「无匹配」。橙虚线是在 [0.05, 1] 内使重建终点平方误差最小的 T′。所有距离使用原始模型输出，图像显示窗口为 [−1,1]。

复用三个训练种子的权重，每个看相同的 512 个测试图像与噪声配对，在六个输入时刻各查询一次。9,216 次观测均未进入 2% 容差。同一配对在不同权重和时刻重复使用。三个模型在 t=0.25、0.50、0.875 的最近距离中位数分别约为路径全长的 26%、18%、13%。相同三个时刻，让重建终点误差最小的 T′ 中位数约为 0.969–0.970、0.976–0.977、0.997–0.999。直接拿 Xₜ 做观测时，全部配对的最近 T′ 都还原到了输入 t。

![MNIST 与二维图同为 64 个时间区间，另列无匹配概率](mnist_candidate_probability.png)

这张图用和二维图相同的 64 个时间区间、均匀时间先验和 2% 容差。绿色把已知在线上的 Xₜ 当作观测，峰值在 0.50 附近。棕色是同一次模型查询的真实输出，全部概率落在右侧的无匹配类别。MNIST 中固定起点和配对图像后使用一条直线，二维图的参考是解析速度场积分出来的轨迹，后者可出现相隔的多段匹配。两图的输入状态与参考路径来源有差异。

![MNIST 三次重复的距离与终点 Oracle](mnist_summary.png)

距离图的带宽为各训练重复内的第 10 至第 90 百分位。对每个样本使用离线最优 T′ 后，三套模型在 t=0.50 的终点像素 MSE 分别下降 1.86%、1.77%、1.72%，是这六个查询时刻中收益最大的一档。这个上限适用于已知配对的直线和 [0.05, 1] 内的单一缩放。评估更强的 X₁ 模型时应先复用同一批配对，比较最近路径距离和上述离线上限。此处用已知图像和噪声构造训练形式的 Xₜ。真实生成轨迹、自然图像、MNIST 训练得到的 T′ 概率模型仍待单独验证。 [按训练种子与时刻汇总](mnist_summary.csv) · [种子及数据哈希](mnist_meta.json) · [权重来源与哈希](<../2026-12-14 MNIST 起点与预算/README.md#范围和复现>)

## 复跑

本地 Windows，CPU 双线程，PyTorch 2.11、NumPy 2.3.5、Matplotlib 3.10.6。环境中的 NumPy 单独导入时，在 BLAS 自检报 Windows `0xc06d007e`。仅在当前进程预加载 PyTorch 自带的 `libiomp5md.dll`，已单独验证 NumPy 导入及矩阵乘法通过。以下命令使用同样验证通过的进程内预导入 PyTorch 方式，未修改共享 Python 安装。从仓库根目录运行，MNIST 输出目录须为新目录。

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
$env:PYTHONDONTWRITEBYTECODE='1'
$launch = 'import runpy, sys, torch; from pathlib import Path; sys.argv = sys.argv[1:]; sys.path.insert(0, str(Path(sys.argv[0]).parent)); runpy.run_path(sys.argv[0], run_name="__main__")'
python -c $launch studies/synthetic_2d_bayes/plot_timeprime_posterior.py `
  '.shared/artifacts/2026-12-14-pr2-run-detail/runs/2026-12-14 T-prime 当前状态概率曲线' `
  --metrics 'docs/运行记录 Run Record/2026-12-14 T-prime 当前状态概率曲线/metrics.csv' `
  --overview '.tmp/tprime-six-datasets-replay.png'
python -c $launch studies/mnist_origin/plot_timeprime_reference.py '.tmp/tprime-mnist-replay' `
  --prior 'docs/运行记录 Run Record/2026-12-14 MNIST 起点与预算'
```
