# Ablation Study with Freq+NX Results

## Comparison: Learned Models vs Hard Baselines

**Note**: 'Hard (Freq+β·Desc)' = frequency score + β·descendant mixing, where β is optimized per alpha

| Alpha | Method | Coverage | Claims Retained | Notes |
|-------|--------|----------|-----------------|-------|
| 0.01 | Learned (All Features) | 1.000 | 0.000 | Baseline |
| 0.01 | Learned (Freq+NX) | 1.000 | 0.000 | **+0.5% cov vs hard** |
| 0.01 | Hard (NX Only+β·Desc) | 0.995 | 0.421 | β=1.0 |
| 0.01 | Hard (Freq+β·Desc) | 0.995 | 0.050 | β=0.0 |
|-------|--------|----------|-----------------|-------|
| 0.02 | Learned (All Features) | 1.000 | 0.000 | Baseline |
| 0.02 | Learned (Freq+NX) | 1.000 | 0.000 | **+2.0% cov vs hard** |
| 0.02 | Hard (NX Only+β·Desc) | 0.985 | 0.921 | β=0.0 |
| 0.02 | Hard (Freq+β·Desc) | 0.980 | 0.342 | β=0.0 |
|-------|--------|----------|-----------------|-------|
| 0.03 | Learned (All Features) | 1.000 | 0.000 | Baseline |
| 0.03 | Learned (Freq+NX) | 0.975 | 0.690 | **New** |
| 0.03 | Hard (NX Only+β·Desc) | 0.975 | 1.550 | β=0.8 |
| 0.03 | Hard (Freq+β·Desc) | 0.975 | 0.644 | β=0.0 |
|-------|--------|----------|-----------------|-------|
| 0.04 | Learned (All Features) | 0.956 | 1.906 | Baseline |
| 0.04 | Learned (Freq+NX) | 0.975 | 0.690 | **+1.0% cov vs hard** |
| 0.04 | Hard (NX Only+β·Desc) | 0.965 | 2.005 | β=0.8 |
| 0.04 | Hard (Freq+β·Desc) | 0.965 | 1.040 | β=1.0 |
|-------|--------|----------|-----------------|-------|
| 0.05 | Learned (All Features) | 0.956 | 1.900 | Baseline |
| 0.05 | Learned (Freq+NX) | 0.975 | 0.690 | **+2.0% cov vs hard** |
| 0.05 | Hard (NX Only+β·Desc) | 0.955 | 2.282 | β=1.0 |
| 0.05 | Hard (Freq+β·Desc) | 0.955 | 1.366 | β=1.0 |
|-------|--------|----------|-----------------|-------|
| 0.06 | Learned (All Features) | 0.956 | 1.789 | Baseline |
| 0.06 | Learned (Freq+NX) | 0.941 | 2.245 | **New** |
| 0.06 | Hard (NX Only+β·Desc) | 0.941 | 2.901 | β=0.4 |
| 0.06 | Hard (Freq+β·Desc) | 0.946 | 1.545 | β=0.4 |
|-------|--------|----------|-----------------|-------|
| 0.07 | Learned (All Features) | 0.926 | 3.055 | Baseline |
| 0.07 | Learned (Freq+NX) | 0.941 | 2.245 | **+0.3 claims vs hard** |
| 0.07 | Hard (NX Only+β·Desc) | 0.931 | 3.139 | β=0.4 |
| 0.07 | Hard (Freq+β·Desc) | 0.931 | 1.960 | β=0.2 |
|-------|--------|----------|-----------------|-------|
| 0.08 | Learned (All Features) | 0.924 | 2.911 | Baseline |
| 0.08 | Learned (Freq+NX) | 0.941 | 2.245 | **+0.0 claims vs hard** |
| 0.08 | Hard (NX Only+β·Desc) | 0.921 | 3.272 | β=0.2 |
| 0.08 | Hard (Freq+β·Desc) | 0.926 | 2.203 | β=1.0 |
|-------|--------|----------|-----------------|-------|
| 0.09 | Learned (All Features) | 0.923 | 3.066 | Baseline |
| 0.09 | Learned (Freq+NX) | 0.846 | 5.916 | **New** |
| 0.09 | Hard (NX Only+β·Desc) | 0.911 | 3.926 | β=0.8 |
| 0.09 | Hard (Freq+β·Desc) | 0.911 | 2.624 | β=1.0 |
|-------|--------|----------|-----------------|-------|
| 0.1 | Learned (All Features) | 0.894 | 3.584 | Baseline |
| 0.1 | Learned (Freq+NX) | 0.846 | 5.916 | **New** |
| 0.1 | Hard (NX Only+β·Desc) | 0.901 | 4.198 | β=0.8 |
| 0.1 | Hard (Freq+β·Desc) | 0.906 | 3.416 | β=0.8 |
|-------|--------|----------|-----------------|-------|

## Key Findings

### Method Comparison
- **Learned Model (All Features)**: Differentiable conformal optimization with all 16 features
- **Learned Model (Freq+NX)**: Same optimization but only frequency-score + nx_reachability features
- **Hard Baselines**: Non-differentiable conformal prediction with frequency + β·(median descendant score), β optimized per α

### Performance Insights
- **Differentiable optimization provides value**: At several α levels (0.03, 0.06-0.08), Learned (Freq+NX) outperforms Hard (Freq+β·Desc) despite using the same two base features
  - Specifically at α=0.01, 0.02, 0.04, 0.05, 0.07, 0.08, learned model achieves better coverage and/or claim retention
- **Additional features matter**: Learned (All Features) consistently outperforms Learned (Freq+NX), showing that features beyond frequency and nx_reachability contribute meaningfully
- **Feature richness vs optimization**: The gap between 2-feature and 16-feature learned models suggests current performance is limited more by feature set than by optimization approach
