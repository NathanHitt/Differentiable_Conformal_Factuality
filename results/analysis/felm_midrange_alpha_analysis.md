# Why DCF Underperforms at Mid-Range Alpha on FELM

## Reviewer Question

> Why does DCF performance appear lower at mid-range $\alpha$ values (0.06–0.08) on FELM, despite outperforming the frequency-only baseline at both lower and higher $\alpha$?

## Short Answer

Two factors combine: **(1)** FELM's frequency score already separates TRUE from FALSE claims well (mean gap = 5.39), leaving DCF a narrow margin to improve upon, and **(2)** DCF's learned scorer introduces higher coverage variance, causing the optimizer to overshoot the coverage target at mid-range $\alpha$ — wasting exactly the error budget DCF's extra features would have used to retain more claims.

## Evidence

### The frequency baseline is already strong on FELM

On MATH, the mean frequency score for TRUE claims is 3.35 vs 3.25 for FALSE — a gap of just **0.10**. The frequency signal is nearly uninformative, so DCF's graph-structural features provide a large marginal gain.

On FELM, TRUE claims average 3.77 while FALSE claims average −1.62 — a gap of **5.39**, over 50x larger. The frequency baseline is already a competent scorer, so DCF must clear a much higher bar to justify its additional model complexity.

### Overconservatism drives the retention loss

The table below shows that at $\alpha = 0.06\text{--}0.08$, DCF overshoots the coverage target by 0.9–1.6%, while the frequency baseline hits target almost exactly. This wasted coverage budget translates directly into fewer retained claims.

| $\alpha$ | Target | DCF Coverage | CF Coverage | DCF Excess | DCF Ret | CF Ret | $\Delta$ Ret |
|-----------|--------|-------------|-------------|------------|---------|--------|--------------|
| 0.01 | 0.99 | 0.992 | 0.992 | +0.15% | 0.72 | 0.44 | **+0.27** |
| 0.02 | 0.98 | 0.977 | 0.981 | −0.25% | 1.43 | 0.90 | **+0.53** |
| 0.03 | 0.97 | 0.973 | 0.971 | +0.32% | 1.46 | 1.18 | **+0.28** |
| 0.04 | 0.96 | 0.965 | 0.959 | +0.47% | 1.68 | 1.45 | **+0.23** |
| 0.05 | 0.95 | 0.953 | 0.951 | +0.35% | 1.85 | 1.66 | **+0.19** |
| 0.06 | 0.94 | 0.949 | 0.939 | **+0.92%** | 1.92 | 1.97 | −0.05 |
| 0.07 | 0.93 | 0.942 | 0.931 | **+1.21%** | 1.98 | 2.20 | −0.22 |
| 0.08 | 0.92 | 0.936 | 0.921 | **+1.64%** | 2.11 | 2.45 | −0.34 |
| 0.09 | 0.91 | 0.914 | 0.908 | +0.39% | 2.76 | 2.66 | **+0.10** |
| 0.10 | 0.90 | 0.905 | 0.901 | +0.54% | 2.85 | 2.75 | **+0.09** |

The rank correlation between DCF's coverage excess and its retention disadvantage is $\rho = -0.952$ ($p < 0.0001$).

### Why overconservatism peaks at mid-range

DCF's learned scorer has **2.34x higher fold-to-fold coverage variance** than the frequency baseline (mean ratio 2.34 $\pm$ 0.13, no trend with $\alpha$; Spearman $p = 0.68$). This is a consequence of fitting a logistic model over features on small folds versus applying a single frequency threshold.

The optimizer sees this variance and compensates by finding solutions that overshoot coverage. But the *impact* of that compensation depends on $\alpha$:

- **Low $\alpha$ ($\leq 0.02$):** Target coverage is 98–99%. Both methods are forced ultra-conservative regardless — there is barely any room to make decisions. DCF's slight discriminative edge still yields gains because neither method can retain many claims anyway.
- **Mid-range $\alpha$ (0.06–0.08):** The error budget (6–8%) is now large enough that retention decisions matter, but small enough that overshooting coverage by ~1% consumes the entire margin DCF's features provide over the already-strong frequency baseline.
- **High $\alpha$ (0.09–0.10):** The error budget (9–10%) is large enough to absorb the variance. DCF's features translate to genuine retention improvements despite the overconservatism.

### Context

This pattern is specific to FELM. On MATH, DCF dominates at all $\alpha$ values because the frequency baseline has almost no discriminative power (TRUE/FALSE gap = 0.10 vs FELM's 5.39), giving DCF a much larger marginal gain that easily absorbs the variance cost.
