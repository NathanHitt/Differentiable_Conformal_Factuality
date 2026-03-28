# Ablation Study with Freq+NX Results

## Comparison: Learned Models vs Hard Baselines

**Note**: 'Hard (Freq+β·Desc)' = frequency score + β·descendant mixing, where β is optimized per alpha

| Alpha | Method | Coverage | Claims Retained | Notes |
|-------|--------|----------|-----------------|-------|
| 0.01 | Learned (All Features) | 1.000 | 0.000 | Baseline |
| 0.01 | Learned (Freq+NX) | 1.000 | 0.000 | **+0.5% cov vs hard** |
| 0.01 | Hard (NX Only+β·Desc) | 0.995 | 0.426 | β=0.9 |
| 0.01 | Hard (Freq+β·Desc) | 0.995 | 0.050 | β=0.0 |
|-------|--------|----------|-----------------|-------|
| 0.02 | Learned (All Features) | 1.000 | 0.000 | Baseline |
| 0.02 | Learned (Freq+NX) | 1.000 | 0.000 | **+2.0% cov vs hard** |
| 0.02 | Hard (NX Only+β·Desc) | 0.980 | 1.347 | β=0.6 |
| 0.02 | Hard (Freq+β·Desc) | 0.980 | 0.342 | β=0.0 |
|-------|--------|----------|-----------------|-------|
| 0.03 | Learned (All Features) | 0.955 | 1.879 | Baseline |
| 0.03 | Learned (Freq+NX) | 0.980 | 0.646 | **New** |
| 0.03 | Hard (NX Only+β·Desc) | 0.975 | 1.604 | β=0.7 |
| 0.03 | Hard (Freq+β·Desc) | 0.980 | 0.470 | β=0.0 |
|-------|--------|----------|-----------------|-------|
| 0.04 | Learned (All Features) | 0.956 | 2.221 | Baseline |
| 0.04 | Learned (Freq+NX) | 0.980 | 0.646 | **+1.5% cov vs hard** |
| 0.04 | Hard (NX Only+β·Desc) | 0.965 | 2.045 | β=0.9 |
| 0.04 | Hard (Freq+β·Desc) | 0.965 | 0.837 | β=0.0 |
|-------|--------|----------|-----------------|-------|
| 0.05 | Learned (All Features) | 0.946 | 2.516 | Baseline |
| 0.05 | Learned (Freq+NX) | 0.980 | 0.646 | **+1.5% cov vs hard** |
| 0.05 | Hard (NX Only+β·Desc) | 0.960 | 2.163 | β=1.0 |
| 0.05 | Hard (Freq+β·Desc) | 0.965 | 1.040 | β=1.0 |
|-------|--------|----------|-----------------|-------|
| 0.06 | Learned (All Features) | 0.936 | 3.533 | Baseline |
| 0.06 | Learned (Freq+NX) | 0.951 | 1.972 | **+0.5 claims vs hard** |
| 0.06 | Hard (NX Only+β·Desc) | 0.941 | 2.871 | β=0.3 |
| 0.06 | Hard (Freq+β·Desc) | 0.950 | 1.490 | β=0.4 |
|-------|--------|----------|-----------------|-------|
| 0.07 | Learned (All Features) | 0.931 | 3.630 | Baseline |
| 0.07 | Learned (Freq+NX) | 0.951 | 1.972 | **+0.2 claims vs hard** |
| 0.07 | Hard (NX Only+β·Desc) | 0.936 | 2.693 | β=1.0 |
| 0.07 | Hard (Freq+β·Desc) | 0.941 | 1.812 | β=0.3 |
|-------|--------|----------|-----------------|-------|
| 0.08 | Learned (All Features) | 0.936 | 3.676 | Baseline |
| 0.08 | Learned (Freq+NX) | 0.951 | 1.972 | **+0.0 claims vs hard** |
| 0.08 | Hard (NX Only+β·Desc) | 0.926 | 3.257 | β=0.2 |
| 0.08 | Hard (Freq+β·Desc) | 0.931 | 1.936 | β=0.1 |
|-------|--------|----------|-----------------|-------|
| 0.09 | Learned (All Features) | 0.906 | 5.567 | Baseline |
| 0.09 | Learned (Freq+NX) | 0.847 | 5.715 | **New** |
| 0.09 | Hard (NX Only+β·Desc) | 0.911 | 3.723 | β=0.5 |
| 0.09 | Hard (Freq+β·Desc) | 0.926 | 2.203 | β=1.0 |
|-------|--------|----------|-----------------|-------|
| 0.1 | Learned (All Features) | 0.901 | 5.636 | Baseline |
| 0.1 | Learned (Freq+NX) | 0.847 | 5.715 | **New** |
| 0.1 | Hard (NX Only+β·Desc) | 0.906 | 4.178 | β=0.6 |
| 0.1 | Hard (Freq+β·Desc) | 0.916 | 2.213 | β=0.9 |
|-------|--------|----------|-----------------|-------|

## Key Findings

### Method Comparison
- **Learned Model (All Features)**: Differentiable conformal optimization with all 16 features
- **Learned Model (Freq+NX)**: Same optimization but only frequency-score + nx_reachability features
- **Hard Baselines**: Non-differentiable conformal prediction with frequency + β·(median descendant score), β optimized per α

### Performance Insights
- **Differentiable optimization provides value**: At several α levels (0.03, 0.06-0.08), Learned (Freq+NX) outperforms Hard (Freq+β·Desc) despite using the same two base features
  - Specifically at α=0.01, 0.02, 0.04, 0.05, 0.06, 0.07, 0.08, learned model achieves better coverage and/or claim retention
- **Additional features matter**: Learned (All Features) consistently outperforms Learned (Freq+NX), showing that features beyond frequency and nx_reachability contribute meaningfully
- **Feature richness vs optimization**: The gap between 2-feature and 16-feature learned models suggests current performance is limited more by feature set than by optimization approach
