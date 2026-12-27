# Checkpoint 验证报告（epoch 26）

> 日期：2026-12-05
> 模型：`checkpoints/multi_task_implicit_learner_logistic_gpt_best_config_d128h8B4096_normal_prior_optuna/best-model-epoch=26-val_loss=0.22.ckpt`
> 结论：**checkpoint 可正常加载并完成官方评估流程；先验前缀（with prefix）明显优于无前缀（no prefix），模型工作正常。**

## 1. 选哪个 checkpoint

| 文件 | epoch | global_step | best val_loss |
|---|---|---|---|
| best-model-epoch=07-val_loss=0.27.ckpt | 7 | 784 | 0.2750 |
| best-model-epoch=08-val_loss=0.28.ckpt | 8 | 882 | 0.2750 |
| best-model-epoch=09-val_loss=0.27.ckpt | 9 | 980 | 0.2744 |
| **best-model-epoch=26-val_loss=0.22.ckpt** | **26** | **26379** | **0.2244** |

用 `best-model-epoch=26-val_loss=0.22.ckpt`（val_loss 最低，1,587,905 参数）。
文件名里的 val_loss 是四舍五入值，真实值见上表（从 checkpoint 的 `callbacks` 字段读出）。

## 2. 本次验证做了什么

按 `src/eval_logistic.py` 的官方 5 步流程跑通：

1. `generate_data`：生成神经模型与基线共用的测试 episode（`test_data.pt`）
2. `eval_neural`：同一 checkpoint 分别在有先验前缀 / 无先验前缀下预测
3. `eval_baseline`：Pyro NUTS 跑 `mcmc` oracle（与真实先验一致）
4. `merge_baseline_shards` + `merge`：合并成 `final_results_ctx20.pt`
5. `plot_logistic`：与 oracle 比 **Bernoulli KL / TV**

本次实际跑了两档：**正式口径 60 draws × 100 queries（10000 MCMC samples）**，以及早先 2 draws × 20 queries 的快速冒烟。

## 3. 结果

### 3.1 正式口径（60 draws × 100 queries，MCMC 10000 samples，seed 0）

结果文件在 `results/verify_epoch26/normal_prior/wmean*_ctx20_60draws_100queries_seed0/`。

| prior_mean | KL with prefix | KL no prefix | TV with prefix | TV no prefix |
|---|---|---|---|---|
| 0.0 | **0.141395 ± 0.008256** | 0.217893 ± 0.009008 | **0.178240 ± 0.005628** | 0.226950 ± 0.004783 |
| 4.0 | **0.062032 ± 0.005793** | 0.535524 ± 0.028363 | **0.060354 ± 0.003099** | 0.157553 ± 0.004761 |
| 8.0 | **0.054721 ± 0.005712** | 0.881398 ± 0.029175 | **0.038191 ± 0.002276** | 0.166030 ± 0.003310 |

（n=60；± 后为 stderr。表里 `mcmc` 行是 oracle 与自身比较，KL≈0.0014/0.0007/0.0004，用于确认 MCMC 收敛，不是方法对比。）

解读：三个先验中心下 prefix 都显著更好；先验偏离默认中心越远（4、8），无前缀模型退化越严重，而带前缀的 MT-ICL 仍稳定接近 oracle。

### 3.2 快速冒烟（2 draws × 20 queries，1000 MCMC samples，仅用于自检）

| prior_mean | with prefix | no prefix | 结论 |
|---|---|---|---|
| 0.0 | 0.236989 | 0.240386 | 几乎持平（该先验中心本来就是模型默认中心） |
| 4.0 | **0.211998** | 0.795201 | 前缀显著更好 |
| 8.0 | **0.125773** | 1.268051 | 前缀显著更好 |

> 本目录里的结果文件是手动分步命令产生的，`--model-name` 用了 `verify_prefix` / `verify_no_prefix`；脚本默认 tag 是 `mticl_epoch26`，只影响文件名，数值相同。

### 3.3 不重跑，直接看结果

只需要 `final_results_ctx20.pt`（`merge` 的产物）。同目录其余 `.pt` 都是中间文件：

| 文件 | 作用 |
|---|---|
| `test_data.pt` | 测试 episode（输入） |
| `mticl_epoch26_{prefix,no_prefix}_results.pt` | 神经模型预测 |
| `baseline_mcmc_shard_0_60.pt` / `baseline_mcmc_merged.pt` | oracle 预测 |
| `final_results_ctx20.pt` | 合并后的全部结果，**出表/画图只用它** |

一键汇总所有 run（不需要 PYTHONPATH）：

```bash
python mysh/show_results.py --root results/verify_epoch26
```

单个 run 出表 + 图：

```bash
python src/plot_logistic.py \
  --results-path results/verify_epoch26/normal_prior/wmean4_ctx20_60draws_100queries_seed0/final_results_ctx20.pt \
  --oracle mcmc --metric kl --methods mcmc \
  --neural-keys prefix no_prefix --neural-band \
  --plot-out verify_epoch26/plots/kl_wmean4.png --table-only-k 1000
```

- `--skip-plot`：只出表，不画图
- `--no-table`：只画图，不出表
- `--metric tv`：换 TV
- 本机若报 `libiomp5md.dll` / Qt 错误，先设 `KMP_DUPLICATE_LIB_OK=TRUE`、`MPLBACKEND=Agg`

## 4. 如何复现 / 正式跑

### 一键脚本（推荐）

Windows PowerShell：

```powershell
# 冒烟（约 1 分钟，CPU）
pwsh -File mysh\verify_checkpoint.ps1 -Draws 2 -Queries 20 -McmcSamples 1000 -McmcWarmup 200 -Out verify_smoke

# 正式（论文口径：60 draws × 100 queries；MCMC 基线很慢，建议 GPU 机器 + 分片）
pwsh -File mysh\verify_checkpoint.ps1 -Draws 60 -Queries 100 -McmcSamples 10000 -Out results/verify_epoch26
```

Linux / Git Bash：

```bash
DRAWS=60 QUERIES=100 MCMC_SAMPLES=10000 OUT=results/verify_epoch26 \
  bash mysh/verify_checkpoint.sh
```

两个脚本都默认使用 epoch 26 的 checkpoint，也可以用第一个参数 / `-Checkpoint` 指定其他 ckpt。

### 手动分步（等价）

```bash
export PYTHONPATH="$PWD:$PWD/src"     # Windows 用分号 ; 分隔
export PYTHONUTF8=1

CKPT=checkpoints/multi_task_implicit_learner_logistic_gpt_best_config_d128h8B4096_normal_prior_optuna/best-model-epoch=26-val_loss=0.22.ckpt
COMMON="--prior-dist normal --prior-mean 4.0 --prior-scale 1.0 --transform-name identity \
  --num-prior-tasks 20 --sequence-length 50 --baseline-context-len 20 \
  --num-query-points 100 --num-test-draws 60 --seed 0 --output-root results/verify_epoch26"

python src/eval_logistic.py --mode generate_data $COMMON
python src/eval_logistic.py --mode eval_neural $COMMON \
  --model-name mticl_epoch26_prefix --checkpoint-path "$CKPT" --neural-key prefix
python src/eval_logistic.py --mode eval_neural $COMMON \
  --model-name mticl_epoch26_no_prefix --checkpoint-path "$CKPT" \
  --neural-no-prior-tasks --neural-key no_prefix
python src/eval_logistic.py --mode eval_baseline $COMMON \
  --baseline-types mcmc --mcmc-oracle-num-samples 10000 --mcmc-warmup-steps 1000 \
  --mcmc-thinning 10 --k-list 100 500 1000
python src/eval_logistic.py --mode merge_baseline_shards $COMMON --baseline-types mcmc
python src/eval_logistic.py --mode merge $COMMON --baseline-types mcmc \
  --model-name mticl_epoch26_prefix --model-name2 mticl_epoch26_no_prefix
python src/plot_logistic.py \
  --results-path results/verify_epoch26/normal_prior/wmean4_ctx20_60draws_100queries_seed0/final_results_ctx20.pt \
  --oracle mcmc --metric kl --methods mcmc --neural-keys prefix no_prefix \
  --skip-plot --table-only-k 1000
```

先验均值扫描：把 `--prior-mean` 依次改成 `0.0 / 4.0 / 8.0 / 10.0`（论文口径），结果会落到不同 `wmean*` 子目录。

## 5. 注意事项

1. **必须用 `--checkpoint-path` 直接指定 ckpt**。默认路径会把 `--model-name` 拼进 `checkpoints/multi_task_implicit_learner_logistic_<model-name>/`，与本目录的实验名对不上。
2. **`--model-name` 决定输出文件名**，不是模型结构；同一个 ckpt 可以起不同名字做 prefix / no-prefix 对照。
3. **`merge` 前必须先有 `baseline_<type>_merged.pt`**，否则 `FileNotFoundError`；只跑 `eval_neural` 只能得到预测，得不到 KL/TV。
4. **`mcmc` 基线在 CPU 上很慢**，正式跑用 `--draw-start/--draw-end` 分片，再用 `merge_baseline_shards` 合并；`mcmc_hier`/`svi` 更慢。
5. **输出目录由参数拼成**：`<output-root>/normal_prior/wmean{prior_mean}_ctx{ctx}_{draws}draws_{queries}queries_seed{seed}/`，改任一参数都会写到新目录。
6. 本机环境说明：系统 Python 3.14 只有 CPU 版 torch，缺 `pytorch-lightning` / `pyro-ppl`。本次验证把这两个包及依赖装到了 `%LOCALAPPDATA%\mticl-eval-deps`（没有动系统 site-packages），`mysh\verify_checkpoint.ps1` 会自动把它加进 `PYTHONPATH`。正式训练/评估建议按 `environment.yml` 建 `mticl` conda 环境并在 GPU 上跑。
7. 本报告数字是 **2 draws × 20 queries** 的 smoke 结果，只用于确认“模型能加载、能推理、前缀有效”；论文数字需要 60 draws × 100 queries，并跑齐 `mcmc/mcmc_hier/svi/svi_hier` 基线。
