# PSLM v2 实验摘要
日期：2026-06-27T22:10:16.053428

| 实验 | 状态 | 关键指标 |
|-----------|--------|------------|
| E0_feature_validation | 成功 | 特征提取仿真：r=1.000, mae=0.016 |
| E1_convergence | 勉强 | 收敛性：all_converged=True, mean_dist=0.000 |
| E2_critical_period | 成功 | 关键期：exp_conv=277, const_conv=500 |
| E3_user_switch | 成功 | 用户切换：crossover_increasing=True |
| E4_repeatability | 成功 | 可重复性：avg_DTW=0.0027 |
| E4 | 失败 | Exception: Object of type bool is not JSON serializable |
| E5_baselines | 勉强 | 基线：PSLM=0.6354, MA=0.0533, Fixed=0.6375 |
| E5 | 失败 | Exception: Object of type bool is not JSON serializable |
| E6_ablations | 成功 | 消融研究完成 |
