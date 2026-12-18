# ImageNet 预训练 JiT 的终点图和 T′ 读数

用公开的预训练 JiT-B/16 跑出六个 ImageNet 256×256 类别的图，复用了权重，没有训练图像生成模型。第 8 次查询后，多数图的主体已经成形，后续仍在增加细节。六个样本的 T′ 都在第一步超过 0.99，当时图还很模糊。最终图更清楚，但第 32 次的读数全部低于 0.99。

![预训练 JiT-B/16 固定起点的真实生成图，CFG 3](jit_cfg3_outputs.jpg)

## 实验口径

JiT 的网络直接输出干净 RGB 图。作者的训练代码将该输出换算为速度再计算平方损失，等价于对干净图重建误差按时间加权。试跑使用公开 Diffusers 转版权重，固定版本 `55bc0293ad8e4de5b94f9728e8d3663814c10bb7`，525,298,808 字节，下载后核对 SHA256 并用固定配置严格加载。在项目临时目录装 Diffusers 0.36.0，未改原 Python 环境。 [作者仓库](https://github.com/LTH14/JiT) · [训练及原始采样实现](https://github.com/LTH14/JiT/blob/main/denoiser.py) · [本次权重文件](https://huggingface.co/BiliSakura/JiT-diffusers/blob/55bc0293ad8e4de5b94f9728e8d3663814c10bb7/JiT-B-16/transformer/diffusion_pytorch_model.safetensors)

两组共享六份固定噪声与六个指定类别，32 步均匀 Euler，从 t=0 到最后一次查询 t=31/32，速度换算分母下限沿用作者的 0.05。CFG 1 每个样本共 32 次模型求值。CFG 3 只在 0.1<t<1 时加入无条件分支，每个样本共 60 次模型求值。CFG 3 的中间图和位置分数均用当前实际更新所用的引导后终点预测，最后一列单列 Euler 完成后的图。RTX 5090 D v2，模型内部 bf16 autocast、Euler float32，总计约 27 秒。只评估这六个固定样本，没有估算 FID 或作正式质量比较。 [单分支 32 次求值图](<../2026-12-15 逐样本证据索引.md#readout>) · [实际配置和权重哈希](meta.json)

## 时间读数

用本地 ADM ImageNet 256 参考包的 1,536 张图构造已知混合时间，拟合一个像素空间的线性校准器。另取不重叠的 512 张图和新的噪声作一次留出验收。校准器以初始噪声相关性为基础，输入也包含图像亮度、能量及相邻像素差异。整体 t 的平均绝对误差为 0.00072，t≥0.98 的 91 个留出混合样本为 0.00096。仅看噪声相关性的读数在这两个集合上分别为 0.00071 和 0.00094。生成时只读冻结 JiT 当次输出与同一噪声起点，没有配对参考图或 L2 对照，也不回写生成状态。 [生成读数](<../2026-12-15 逐样本证据索引.md#readout>) · [已知时间校准结果](time_calibration.json)

![六张图的 32 步 T′ 曲线，虚线是 0.99](jit_tprime.png)

CFG 1 和 CFG 3 在第一步还未启用额外引导，首步读数相同，为 0.9963–0.9987。第 32 步预测图的读数在 CFG 1 为 0.9510–0.9871，在 CFG 3 为 0.9474–0.9860。两组的每条曲线最后读数均低于首步。已知混合验证表明读数能识别人为保留的原始噪声。第一步的低细节图也可以与原始噪声近乎不相关，所以该读数在实际生成中无法单独作为图像清晰度、终点距离或提前停止的依据。

## 本地复跑

权重、配置、已核对的加载代码和隔离依赖在 `.tmp/jit-imagenet-pretrained-55bc029/`。原始逐步 RGB 数组及初始噪声在 `.tmp/jit-imagenet-preview-169300/`。下列使用现有权重并输出到新目录。

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
python studies/jit_imagenet256/preview_endpoints.py '.tmp/jit-imagenet-preview-replay' `
  --checkpoint-dir '.tmp/jit-imagenet-pretrained-55bc029'
python studies/jit_imagenet256/read_endpoint_times.py '.tmp/jit-imagenet-time-replay' `
  --preview '.tmp/jit-imagenet-preview-replay'
```

[生成入口](../../../../studies/jit_imagenet256/preview_endpoints.py) · [时间校准和读数入口](../../../../studies/jit_imagenet256/read_endpoint_times.py)

## 在 ImageNet 上重新训练神经网络 Predict-T

前述校准器是在 ImageNet 上重新拟合的线性模型。本轮另训练两个各有两层 48 单元的神经网络，每个做三次随机初始化。一种直接回归混合时间，另一种学习如何修正初始噪声投影。每种都用此前线性实验未使用的图像索引 2048–6143，按次序分为 3,072 张训练图、512 张验证图、512 张测试图。用固定的新噪声种子合成已知时间。训练按验证集选择权重，再读取原六条 JiT 生成轨迹，生成权重、步数和图像输出均未改动。

| 方法 | 测试集平均绝对时间误差 | 真实 t≥0.98 的 90 个样本平均误差 |
| --- | ---: | ---: |
| 噪声投影 | 0.00074 | 0.00090 |
| 神经网络直接预测 | 0.00284–0.00298 | 0.00313–0.00364 |
| 神经网络修正噪声投影 | 约 0.00074 | 约 0.00090 |

![ImageNet 重训的直接 Predict-T，虚线是 0.99](jit_neural_tprime.png)

两种网络、三次初始化、两种 CFG 和六个类别共得 72 条曲线。所有曲线第一步都达到 0.99，末步均低于各自的第一步。直接预测网络第一步为 0.9946–1.0000，末步为 0.9491–0.9980；末步共 2 个读数仍达 0.99。神经网络修正噪声投影在末步没有达到 0.99 的读数。训练目标仍是已知的人工混合时刻。已知混合比例可以估准，同一监督口径下重训仍未使 JiT 的预测时间读数和图像成形程度同向。 [留出汇总](neural_mix_validation.csv) · [神经网络逐步读数](<../2026-12-15 逐样本证据索引.md#readout>) · [训练和切分配置](neural_time_meta.json)

六份神经网络权重保存在本机 `.tmp/jit-imagenet-neural-time-169320/`。 [重训脚本](../../../../studies/jit_imagenet256/train_endpoint_time.py)

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
python studies/jit_imagenet256/train_endpoint_time.py '.tmp/jit-imagenet-neural-time-replay' `
  --preview '.tmp/jit-imagenet-preview-169300'
```

## 完整条件的配对对照

此前[二维候选曲线模型](<../2026-12-14 T-prime 当前状态概率曲线/README.md>)已同时使用原始 X₀、实际当前状态 Xₜ、查询时间 t 与当次终点预测。本轮在 ImageNet 上使用这些条件，先与原图像统计模型作消融。实际 Xₜ 从原始 X₀、逐步保存的终点输出和原 Euler 更新式恢复。两种 CFG 共 384 个实际 Xₜ，重放最终图与原 RGB 值逐项一致。重放缓存位于 `.tmp/jit-imagenet-time-conditions-169300/replayed_states.npz`。

### 有真实混合时间的留出数据

复用上节相同的 3,072/512/512 张图像切分、原始噪声与 T′ 混合比例。另用独立随机流为同一对 X₀、X₁ 选择当前 t，构造 Xₜ；在测试集上也分别固定当前 t=0.25、0.50、0.75，仍令待评分图的真实 T′ 随样本变化。四组都用同结构的两层 MLP、相同训练预算和三个相同初始化种子。完整条件组用两张图各自的像素统计、它们与原始噪声的相关性、图间像素乘积均值与查询时间。训练用人工混合状态提供标签，实生成推理改用实际重放状态。未用隐藏状态或训练生成模型。

| 输入 | 随机查询时间下的留出 MAE | 固定查询 t=0.50 下的留出 MAE |
| --- | ---: | ---: |
| 只给查询 t | 0.2561–0.2617 | 0.2531–0.2578 |
| 原版，给 X₀ 与待评分图 | 0.00284–0.00298 | 0.00284–0.00298 |
| 原版加查询 t | 0.00216–0.00409 | 0.00203–0.00416 |
| 完整条件，再加 Xₜ | 0.00346–0.00493 | 0.00335–0.00466 |

固定 t 时，只给查询时间会让不同样本完全同分。完整条件组没有在这些已知混合测试上取得稳定增益。 [逐条件、种子和固定时间结果](conditional_known_mix.csv)

### 真正的生成轨迹

![完整状态条件在原六个 JiT 样本上的逐步读数](full_condition_tprime.png)

完整条件组的 36 条曲线中，34 条首步达到 0.99，只有 2 条末步仍达到，全部末步读数低于首步。另固定查询 t=0.25、0.50、0.75，按各轨迹再走 4、6 步后的终点图变化给当前六个样本排序。诊断使用 4×4 平均池化后像素的平均绝对变化，未读取真图。原版、加查询 t、完整条件组的平均 Spearman 相关分别为 −0.648、−0.698、−0.627。负值表示同一步分数较高的预测，后面通常改动较小。这个关系在每种估计器的 36 个重复比较中方向一致，但同一批只有六个不同类别的样本。加入 Xₜ 没有改善这个小样本排序，代理指标也无法给生成图片赋予真实 T′。当前结论范围是已测试的像素统计条件，图块隐藏状态仍未评估。 [生成逐步数据](<../2026-12-15 逐样本证据索引.md#readout>) · [固定查询下的排序](conditional_future_rank.csv) · [分割和参数](conditional_time_meta.json)

CPU 两线程。复跑入口可直接重放当前状态，也可加 `--states` 使用已验证的本地缓存，两条入口得到完全相同的表和图。训练好的辅助权重保存在 `.tmp/jit-imagenet-conditional-169330/`。 [对照脚本](../../../../studies/jit_imagenet256/compare_time_conditions.py)

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
$env:PYTHONDONTWRITEBYTECODE='1'
python studies/jit_imagenet256/compare_time_conditions.py '.tmp/jit-imagenet-conditional-replay' `
  --preview '.tmp/jit-imagenet-preview-169300'
```

### 交换当前状态和待评分图

保持原始噪声、查询 t 和读分权重一致。对原有六条生成路径与两种 CFG，取最后一步的终点预测作为构造插值的另一端。它仍是一张生成图，只用于本轮反事实对照。分别把实际 Xₜ 换成沿这条直线的 t 时刻图，把待评分的实际终点预测换成沿直线的 50%、75% 或 95% 混合图。全程只读取已有生成物，冻结估计器。

| 当前查询 t=0.50 时送去评分的图 | 使用实际 Xₜ 的读数 | 使用线性插值 Xₜ 的读数 |
| --- | ---: | ---: |
| 实际终点预测 | 0.9839 | 0.9807 |
| 人工构造的 50% 混合图 | 0.4907 | 0.4898 |
| 人工构造的 75% 混合图 | 0.7321 | 0.7300 |
| 人工构造的 95% 混合图 | 0.9266 | 0.9235 |

在所测五个查询时刻，保留实际终点预测、只交换 Xₜ，读数平均绝对改变量为 0–0.0032。保持实际 Xₜ、换入不同比例的待评分图，分数才明显分开。第一步的当前状态就是 X₀，两个状态版本相同，此时实际终点预测的平均读数仍约为 0.997。这个诊断显示**本次估计器对待评分的终点图比对当前状态更敏感**，且训练时的线性混合图与实际终点预测扮演的角色不同。读数变化小仅描述估计器的反应。插值端点来自同一模型的末步预测，因此构造比例仅是本次干预的已知量。 [逐样本配对读数](<../2026-12-15 逐样本证据索引.md#readout>) · [输入与配置](mix_swap_meta.json) · [复跑脚本](../../../../studies/jit_imagenet256/compare_generated_mixes.py)

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
$env:PYTHONDONTWRITEBYTECODE='1'
python studies/jit_imagenet256/compare_generated_mixes.py '.tmp/jit-imagenet-mix-swap-replay' `
  --preview '.tmp/jit-imagenet-preview-169300' `
  --states '.tmp/jit-imagenet-time-conditions-169300/replayed_states.npz' `
  --clocks '.tmp/jit-imagenet-conditional-169330'
```

## JiT 隐藏状态对照

在同一批已缓存的 JiT 生成状态上，固定 t=0.25、0.50、0.75。对每个 Xₜ 额外做一次冻结 JiT 的无条件前向，取第 7、11 个 Transformer 块的 256 个图块 token，去掉类别 token。用固定随机投影和空间统计压成 48 个数。两个岭回归使用相同完整像素条件，其中一组额外输入这 48 个数。没有改原采样、重新生成图或更新 JiT 权重。一次 GPU 提特征及 CPU 回归约 24 秒，缓存可仅用 CPU 复核。

### 实际生成时，能否预测后面还会改多少

固定当前 t，以再走 4 或 6 步的终点图变化作为离线代理量，沿用 4×4 池化后的平均绝对像素变化。每次留出一个原始噪声，两种 CFG 下该噪声的例子同时留出。各查询时刻分别拟合，CFG 的均值仅用训练样本计算。每个条件只有六条不同类别的轨迹，12 个条件重复使用同一批图。平均排序用 Spearman 相关，正值表示预计改得更多的图，实际也更常改得多。

| 输入 | 后续变化的平均绝对误差 | 平均排序相关 |
| --- | ---: | ---: |
| 像素条件回归 | 0.00318 | −0.162 |
| 像素条件加隐藏状态回归 | 0.00250 | +0.386 |
| 冻结的完整条件 T′ 分数反向排序 | — | +0.605 |

相对同样训练的像素回归，加入隐藏状态后，12 个条件中有 9 个降低了误差，12 个排序相关都提高。旧 T′ 的排序以三份冻结时间模型的平均读数取反，方向复用前轮观测，只作描述性参考；它不预测变化的绝对量，因而没有对应 MAE。这批图上旧分数的排序仍更好。当前只验证了跨这六条不同类别轨迹的关联，尚未验证同类别的多个独立起点。后续变化也不能提供真实 T′。

### 已知混合时间的校准

从上轮同一图像切分中取前 192 张训练、48 张验证、96 张测试，各使用独立的新噪声。查询 t 与待评分图的混合比例分开给定。每张测试图在同一条件下各测一次随机混合、0.50 和 0.99。隐藏状态来自当前输入的冻结无条件前向。训练仅看有真值的人工混合。像素条件和像素加隐藏状态的留出平均绝对时间误差分别为 0.000673、0.000694；在 96 个 t′≥0.98 的样本上，两者均约 0.00102。实际生成中的增益来自后续变化预测这项验证，在已知混合时间校准上没有观察到相同改善。

[固定查询时刻的逐组比较](hidden_future.csv) · [逐留出预测](<../2026-12-15 逐样本证据索引.md#readout>) · [人工混合时间结果](hidden_mix.csv) · [特征提取配置](hidden_meta.json) · [使用缓存复核的配置](hidden_compare_meta.json) · [复跑脚本](../../../../studies/jit_imagenet256/probe_hidden_time.py)

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
$env:PYTHONDONTWRITEBYTECODE='1'
python studies/jit_imagenet256/probe_hidden_time.py '.tmp/jit-hidden-time-replay' `
  --feature-cache '.tmp/jit-hidden-time-169340/hidden_features.npz' `
  --preview '.tmp/jit-imagenet-preview-169300' `
  --states '.tmp/jit-imagenet-time-conditions-169300/replayed_states.npz' `
  --time-scores '.tmp/jit-imagenet-conditional-169330/conditional_generated_trace.csv'
```

重新提取特征时去掉 `--feature-cache` 和 CPU 限制，传入 `--checkpoint-dir '.tmp/jit-imagenet-pretrained-55bc029'`，其余输入一致。
