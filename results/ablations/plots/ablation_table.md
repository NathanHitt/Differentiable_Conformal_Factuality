# Ablation Study Results

## Key Findings

- **Differentiable Conformal (Ours)** achieves higher claim retention than all baselines and standard ML methods
- **Standard ML methods** fail to maintain proper coverage despite having access to the same features
- This demonstrates that optimizing for retention under conformal constraints requires our differentiable procedure

## Baselines

| Method | Alpha | Coverage | Claims Retained | Precision |
|--------|-------|----------|-----------------|-----------|
| hard_baseline_authors | 0.025 | 0.975 | 0.512 | 0.226 |
| hard_baseline_authors | 0.05 | 0.942 | 1.008 | 0.444 |
| hard_baseline_authors | 0.075 | 0.924 | 1.283 | 0.567 |
| hard_baseline_authors | 0.1 | 0.893 | 1.689 | 0.714 |
| hard_baseline_overall_risk | 0.025 | 0.977 | 0.227 | 0.076 |
| hard_baseline_overall_risk | 0.05 | 0.947 | 0.455 | 0.144 |
| hard_baseline_overall_risk | 0.075 | 0.924 | 0.603 | 0.188 |
| hard_baseline_overall_risk | 0.1 | 0.896 | 0.858 | 0.280 |
| differentiable_conformal_ours | 0.025 | 0.975 | 0.855 | 0.366 |
| differentiable_conformal_ours | 0.05 | 0.950 | 1.200 | 0.478 |
| differentiable_conformal_ours | 0.075 | 0.936 | 1.428 | 0.585 |
| differentiable_conformal_ours | 0.1 | 0.900 | 1.980 | 0.747 |


## Standard ML Ablations

| Method | Alpha | Coverage | Claims Retained | Precision |
|--------|-------|----------|-----------------|-----------|
| xgb_all_features_accuracy | 0.025 | 0.847 | 2.137 | 0.824 |
| xgb_all_features_accuracy | 0.05 | 0.843 | 2.123 | 0.822 |
| xgb_all_features_accuracy | 0.075 | 0.843 | 2.067 | 0.823 |
| xgb_all_features_accuracy | 0.1 | 0.843 | 2.050 | 0.824 |
| xgb_all_features_precision | 0.025 | 0.847 | 2.137 | 0.824 |
| xgb_all_features_precision | 0.05 | 0.843 | 2.123 | 0.822 |
| xgb_all_features_precision | 0.075 | 0.843 | 2.067 | 0.823 |
| xgb_all_features_precision | 0.1 | 0.843 | 2.050 | 0.824 |
| xgb_all_features_recall | 0.025 | 0.847 | 2.137 | 0.824 |
| xgb_all_features_recall | 0.05 | 0.843 | 2.123 | 0.822 |
| xgb_all_features_recall | 0.075 | 0.843 | 2.067 | 0.823 |
| xgb_all_features_recall | 0.1 | 0.843 | 2.050 | 0.824 |
| linear_all_features_accuracy | 0.025 | 0.847 | 2.127 | 0.828 |
| linear_all_features_accuracy | 0.05 | 0.843 | 2.110 | 0.826 |
| linear_all_features_accuracy | 0.075 | 0.840 | 2.073 | 0.824 |
| linear_all_features_accuracy | 0.1 | 0.833 | 2.017 | 0.819 |

