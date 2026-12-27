# 先验均值与保留数量对照

在项目根目录运行。沿用已有的 `results/selection`（μ=4，k=10），新增 5 组完整实验。若重跑，请先保留原结果，以下命令会覆盖同名目录中的实验输出。

```powershell
foreach ($mu in 0, 4) {
    foreach ($k in 5, 10, 15) {
        if ($mu -eq 4 -and $k -eq 10) { continue }
        pwsh -NoProfile -File ./run_selection.ps1 --data "results/verify_epoch26/normal_prior/wmean${mu}_ctx20_60draws_100queries_seed0" --k $k --seed 42 --draws 60 --threads 4 --out "results/selection_mu${mu}_k${k}"
        if ($LASTEXITCODE -ne 0) { throw "Evaluation failed" }
    }
}
python -B results/selection_analysis/analyze.py
python -B results/selection_analysis/plot.py
```

- 每个实验目录包含 `settings.json`、`summary.csv`、`draws.csv` 和 `robustness.png`。新实验并行运行，计时受 CPU 竞争影响，不做跨实验耗时对比。复跑命令逐个执行。
- `summary_all.csv` 保存 216 个组合的均值与组间标准误。accuracy 为 0 到 1 的比例，bad_kept 为选入翻转任务数。k 表示本轮筛选预算，实际保留数见 kept。相同均值的 all 和 none 跨 k 重复，none 还跨干扰比例重复。
- `paired.csv` 按任务组编号配对，差值统一为相似度筛选减去对照。accuracy_pp 是百分点，正值表示相似度准确率更高。KL、BCE、TV 差为负表示相似度误差更小。control_k 为对照所在实验预算，全量和无先验的实际保留数固定为 20 和 0。wins、ties、losses 以每组 100 个查询的正确数比较。
- 标准误为 60 个组值或配对差的样本标准差除以 √60。查询输入跨组共享，数据种子为 0，实验种子为 42。标准误不反映跨随机种子或训练轮次的波动。KL 方向为 MCMC 到模型。各均值分别分析，跨均值不做配对检验。
- `ablation.png` 由汇总表生成，中文字体优先选用微软雅黑。未更改训练代码、模型或原评估脚本。
