# 终点监督低步数复测

单环上，训练换时头在 16 次主干调用下优于 AB2 和中点法，仍落后于移位 Euler。四档预算下，换时头与初始半径查表的配对差区间都跨零。这个结果尚不能支持在线观察有额外收益。[原速度实验](<../2026-12-13 低步数缓存与换时/README.md>)保留为历史对照，原来对 16 次预算的建议撤回。

## 重跑原因与协议

[单环主干](../../../../studies/synthetic_2d_bayes/low_nfe_ring.py)原来监督解析径向速度，[早期通用训练函数](../../../../studies/synthetic_2d_bayes/probe_exact_time_posterior_2d.py)原来监督 x₁−x₀。两处现均训练网络从 (xₜ,t) 直接预测配对的二维 x₁，损失为终点平方误差。仅数值积分时计算 (预测终点−xₜ)/(1−t)。换时头另学时间选项，没有速度标签。新单环权重标记 paired_x1_vector，加载旧速度权重测试已确认拒绝。

单环用旋转等变网络，输出沿 xₜ 方向的有符号长度。标准高斯起点与随机角、半径服从 N(2,0.08²) 的终点独立配对，线性插值。四分之三时间均匀采自 [0,1)，其余采自 [0.85,1)。131072 对中留出 4096 对，AdamW 更新 5000 次，每批 512。训练种子 112100 至 112102，各方法共用对应冻结主干。改变了训练标签和监督噪声，无法把新旧差异单独归因于参数化。

[求解与缓存对照](../../../../studies/synthetic_2d_bayes/benchmark_low_nfe.py)用 113100 至 113103 校准。移位 Euler 在六个网格中选择。换时方法先用一半预算取得预测终点 z，再将 z 放在 0.51 到 0.99 的 17 个候选时刻之一，用剩余预算走到终点。Oracle 用已知分位映射选最终半径误差最小者。查表按初始半径分 64 组，[换时头](../../../../studies/synthetic_2d_bayes/verify_low_nfe.py)输入初始半径和 z 的有符号坐标，两者只用校准集的 Oracle 标签。单环上 z 本身由初始半径确定，不能用它证明一般轨迹信息无用。

## 严格主干调用次数

每个训练种子复用 114100 至 114111 共 12 组测试，每组 512 点，独立目标种子加 10000。沿用上轮测试样本，属于纠错复测。四尺度 RBF MMD² × 1000 的 V 统计量越低越好。粗体表示均值最低，未检验所有排名的显著性。

|方法|4|8|16|32|
|---|---:|---:|---:|---:|
|Euler|5.6618|3.7919|3.6660|3.7746|
|移位 Euler|5.0087|3.6946|**3.5900**|**3.6535**|
|AB2|**3.7678**|3.6103|3.7487|3.8548|
|中点|13.8551|3.7683|3.8570|3.9317|
|TeaCache 二维适配|7.5134|3.7363|3.6317|3.6552|
|EasyCache 二维适配|4.2353|**3.3875**|3.6782|3.7734|
|训练换时头|6.4173|3.5990|3.6388|3.8339|
|仅初始半径查表|6.4176|3.5990|3.6388|3.8340|

Oracle 实际调用 36、72、144、288 次，对应 6.4189、3.5989、3.6389、3.8340。它优化配对半径误差，不能视作分布指标的最优界，也没有搜索其他跳出位置和回退。

[汇总](combined.csv)的 v 是上表指标，v1 至 v3 分列三次训练。diff 为本方法减对照的 U 统计量，先在同一测试种子上平均三份权重的配对差，再按测试种子计算双侧 95% t 区间。区间未校正多重比较，也未计入重新训练的不确定性。16、32 次换时头减移位 Euler 分别为 +0.0466 [0.0180, 0.0753] 和 +0.1786 [0.1556, 0.2016]。逐种子见[换时头](strict_learn.csv)及[主干一](seed112100/paired.csv)、[主干二](seed112101/paired.csv)、[主干三](seed112102/paired.csv)。aggregate.csv 是补入严格预算换时头前的中间表。

缓存使用两倍细网格，严格版强制控制刷新次数。调用数按主干计算，缓存判断和小头另有耗时。二维批次共享刷新决策，不能据此推断原生 DiT 加速。另在 115100 至 115115 共 16 组上放开缓存次数限制，见汇总 free 行。8 次目标下 EasyCache 平均 8.23 次得到 4.7177，AB2 为 3.3370，换时头为 3.3570。两组测试样本也不同，无法把排名变化只归因于刷新策略。

## 早期逐步校准复测

[旧方法入口](../../../../studies/synthetic_2d_bayes/test_perstep_calib_2d.py)使用通用二维 MLP，每个分布一次训练，种子 0，测试种子 1000，每组 2000 点。8 次调用结果如下，不与上表跨样本量排名。

|分布|Euler|末端精修|逐步估时|逐步固定 0.9|
|---|---:|---:|---:|---:|
|[单环](ring-perstep.csv)|2.4526|4.0557|75.7445|4.3245|
|[双环](two-perstep.csv)|9.4079|8.7970|27.9225|6.8590|
|[八峰](eight-perstep.csv)|18.4186|14.4298|53.1820|20.6667|

6、8、12 次的九项比较中，旧逐步估时全部劣于 Euler。该头只看外推点，不能代表带固定起点和历史的估时。建议暂停单环调参，先在非径向多峰场检验 8、16 次下在线特征相对起点条件和强求解器的增益。

## 复跑

CPU，PyTorch 2.11.0+cu130，NumPy 2.3.5，主干训练和复核用两个 Torch 线程。下列 PowerShell 从仓库根执行，使用新目录保护原结果。训练记录与权重原位于 .tmp/x1-low-v1 至 v3。复核检查哈希、主干计数、汇总、无缓存命中与密集 Euler 等价、换时续走与显式积分等价。未跑图像任务。

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES='-1'
$p='studies/synthetic_2d_bayes'
$r='.tmp/repro-x1'
foreach ($i in 1..3) {
  $s=112099+$i
  $w="$r/x1-low-v$i"
  $o="$r/seed$s"
  python "$p/low_nfe_ring.py" $w --seed $s
  python "$p/benchmark_low_nfe.py" "$w/field.pt" $o
  python "$p/verify_low_nfe.py" "$w/field.pt" $o "$o/free"
  Copy-Item "$w/training.json" $o
}
python "$p/check_x1_low_nfe.py" $r $r
~~~

早期对照从仓库根用 Python 执行以下代码。

~~~python
import os,sys,csv,time
os.environ['CUDA_VISIBLE_DEVICES']='-1'
sys.path.insert(0,'studies/synthetic_2d_bayes')
import test_perstep_calib_2d as m
m.torch.set_num_threads(2)
assert str(m.DEVICE)=='cpu'
for i,(name,fn) in enumerate([('ring',m.sample_ring),('two',m.sample_two_rings),('eight',m.sample_8_gaussians)]):
 start=time.perf_counter()
 results=m.run_one(fn,0)
 with open('.tmp/repro-x1/'+name+'-perstep.csv','x',newline='') as f:
  w=csv.writer(f,lineterminator='\n')
  w.writerow(['nfe','method','mmd_v','kde_nll'])
  for (k,method),(v,nll) in results.items(): w.writerow([k,method,v,nll])
 print(name,time.perf_counter()-start,[(k,round(v[0],4)) for k,v in results.items() if k[0]==8],flush=True)
~~~
