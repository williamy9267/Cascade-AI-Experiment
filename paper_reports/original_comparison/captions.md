## comparison

Original four-method comparison. Means and 90% normal Monte Carlo confidence intervals use 4,096 held-out paths per compatible method/start, conditional on one selected fitted policy. Each RL variant has one training seed; intervals do not measure across-seed variation. Fixed AI/Human appear only in their compatible initial regime. DGM policies are approximate, not certified optima. Terminal quality is X_T, not g(X_T). Volatility is computed as sqrt([X]_T/T) on each path before averaging.

## sample_path

Selected original Hawkes-PPO illustrative path (batch seed 814000000, batch size 4096, lane 3753). Eight panels show project state, accrued net reward plus g(X_t), incident intensities, realized quadratic variation, regime, switching intensity, applied action and Human mitigation. AI action is clip(a*(t,X)+E,0,1). Controls are unsmoothed; switches occur at 1.46, 3.88, 4.94 and 7.25. This intentionally selected path does not estimate average behavior.

## regimes_incidents

All 20 compatible method/start rows: Human time share and expected state/action incident counts. Symbols and intervals are computed from the same original held-out paths; AI share equals 100% minus Human share. Means and 90% normal Monte Carlo confidence intervals use 4,096 held-out paths per compatible method/start, conditional on one selected fitted policy. Each RL variant has one training seed; intervals do not measure across-seed variation. Fixed AI/Human appear only in their compatible initial regime. DGM policies are approximate, not certified optima. Terminal quality is X_T, not g(X_T).
