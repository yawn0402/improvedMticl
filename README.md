使用 Epoch 26 的分类模型，冻结所有参数。实验只改变推理时放在目标任务前面的示例任务，不需要训练、WandB 或重新采样 MCMC。项目链接：https://github.com/yawn0402/improvedMticl.git

## 在本机复现

在项目根目录打开 PowerShell。第一条命令跑完整实验，第二条只跑两组以检查环境。

```powershell
pwsh -File ./run_selection.ps1
pwsh -File ./run_selection.ps1 --draws 2 --out results/selection_smoke
```

本机默认使用 Anaconda 的 Python 和项目同级的 `.mticl-check` 补充依赖。已激活完整 mticl 环境时可以不用该目录。更换 K 或随机种子时建议指定新目录，例如 `--k 5 --seed 7 --out results/k5_seed7`。同目录重跑会覆盖实验输出。

在 Linux 的 mticl 环境下可运行

```bash
export PYTHONPATH="$PWD:$PWD/src"
python src/eval_prior_selection.py --device cpu
```

若服务器已配置 CUDA，可将 cpu 换成 cuda。权重和数据已被 Git 忽略，单独克隆代码不会包含它们。需要复制 `checkpoints` 中的 Epoch 26 权重及 `results/verify_epoch26/normal_prior/wmean4_ctx20_60draws_100queries_seed0` 中的 `test_data.pt` 和 `final_results_ctx20.pt`，保持路径不变。可用 `--checkpoint` 和 `--data` 指定其他兼容文件和目录。

## 对照设计

默认使用正态先验均值为 4 的 60 组测试任务。每组有 20 个先验任务，每个任务 50 个样本。目标任务有 20 个带标签的上下文样本和 100 个查询点。按固定随机顺序将 0、2、4、6、8、10 个先验任务的标签全部翻转。无额外噪声的逻辑回归中，这相当于将对应权重取负。每组内所有方法共享干扰位置和目标数据。随机筛选在不同干扰比例下保持同一子集。

对每个任务计算特征向量 v = mean[x(2y−1)]。仅用已观测样本计算目标特征。筛选后保持原任务顺序。

| 方法 | 规则 |
| --- | --- |
| none | 只用目标上下文，每组计算一次 |
| all | 全部 20 个先验任务 |
| random | 随机保留 K 个 |
| similarity | 按与目标特征的余弦相似度从高到低取 K 个 |
| median | 取距离先验特征逐维中位数最近的 K 个 |
| hybrid | 相似度排名和接近中位数的排名等权相加，取前 K 个 |

查询标签用保存的目标权重按 Bernoulli(sigmoid(Xw)) 抽样一次，仅用于准确率和 BCE。KL 和 TV 使用同组 MCMC 后验预测作为参考。KL 的方向为 MCMC 到模型。每个查询只关注公共上下文和自身，启动时用原模型独立预测接口抽查三种前缀长度。

## 本机结果

默认 K=10，种子 42，CPU 4 线程。下表为 60 组平均准确率。

| 干扰比例 | 无先验 | 全部 | 随机 | 相似度 | 中位数 | 混合 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 88.68% | 90.62% | 91.73% | 91.77% | 91.73% | 91.73% |
| 30% | 88.68% | 85.15% | 73.08% | 91.68% | 91.67% | 91.68% |
| 50% | 88.68% | 80.12% | 42.10% | 91.72% | 31.52% | 77.28% |

在这组数据中，相似度筛选没有选中翻转任务。50% 干扰时两类任务数量相等，整体中心难以区分哪一类与目标一致。中位数和混合方法每次平均选入约 5.7 和 2.9 个干扰任务。无干扰时随机筛选也有改善，不能把相对全量方法的所有提升都归因于相似度。

该实验只覆盖一个先验均值、一种强干扰和一个随机种子。整组翻转在均值为 4 时容易识别，结果不能直接推广到弱干扰或其他先验。可用 `--data results/verify_epoch26/normal_prior/wmean0_ctx20_60draws_100queries_seed0 --out results/selection_mean0` 做对照。均值为零时取负不改变权重分布，不能预期同样的筛选效果。

## 输出

- `results/selection/summary.csv` 按干扰比例和方法汇总。ms 包含筛选、打包、推理和结果回传，单位为每组 100 个查询的毫秒数，不含加载和绘图。耗时仅供参考。
- `draws.csv` 保存每组的指标、选中任务编号及选入的干扰任务数 bad_kept。
- `settings.json` 记录参数和计算时间。
- `robustness.png` 展示 KL、准确率和耗时。可用 `python src/plot_prior_selection.py results/selection` 从汇总表重新出图。
