# Report-readiness audit: matched-protocol comparative study

Audited 24 September 2026. Source notebook: `D:/ChatGPT/Cascade AI Experiment/detailed_analysis/Matched Protocol Comparative Analysis.ipynb`. The completed scientific run and its exports were not changed; this folder contains an additional audit only. No training or simulation was launched for this audit.

## Verdict

The completed results are internally consistent and usable as fixed-budget, single-seed comparative results. Do not describe every fitted policy as converged or optimal. In particular, both changed-switch-fee fits underperform the feasible original baseline policy valued at the identical changed fee. Their behavioral response should be labelled optimization-sensitive until a further solver check is made.

## Checks passed

- All nine notebook code cells executed without saved error outputs. All 12 changed configurations completed 15,728,640 transitions; the original baseline is reused.
- Hawkes-PPO with filters enabled, training seed 1, simulation step 0.01, decision interval 0.05. Training settings match the original protocol. Fixed background intensity is independent of effort; effort suppresses excitation only.
- Baseline matches all 23 original saved per-path fields exactly, for 4,096 paths under each initial regime (zero maximum difference). Final evaluation uses full float32 matrix multiplication; training retains the original TF32 setting.
- Training checkpoint and recorded source hashes match. Publication export source hashes are current. Tables and intervals agree; all saved path arrays have the expected length and finite values.
- Costs and objective components reconstruct the recorded totals up to float32 accumulation error (maximum per-path residuals about 0.000321 for operating costs and 0.000208 for objective). A few paths have Human time 8.000088 rather than 8 from float32 accumulation; this is about 0.0011 percentage point and immaterial at displayed precision.
- Inspected the rendered main table, oversight responses and baseline event-alignment figures; no missing panels or clipped labels were found.

## Training qualification

Only 6 of the 12 new fits pass the recorded final plateau diagnostic. The six that fail are timescale_050, timescale_200, human_cost_125, switch_fee_050, switch_fee_200 and cross_exc050_cost075. The reused baseline also fails its final plateau diagnostic. Passing this check is not a proof of optimality; failing it does not invalidate the saved trajectories. Two selected checkpoints are at 14,942,208 transitions (timescale_050 and cross_exc150_cost125); all fits still completed the full declared budget.

## Fixed-policy diagnostic for the switch-fee results

The switch fee enters reward only, not physical state transitions or policy observations. Thus the original frozen policy's saved trajectories can be valued exactly, apart from floating-point arithmetic, under either changed fee:

`J_m(original policy) = J_1(original policy) - (m - 1) * original per-switch cost`.

This adjusts only the per-switch fee; the quadratic switching-rate penalty remains unchanged. It compares policies under the SAME cost coefficients and physical model. Higher objective is better.

| Configuration | Initial regime | New fitted objective | Original policy at same fee | Fitted minus original [90% paired interval] |
|---|---|---:|---:|---:|
| switch_fee_050 | AI | -93.720156 | -93.461981 | -0.258174 [-0.316598, -0.199751] |
| switch_fee_050 | Human | -94.649439 | -94.474809 | -0.174630 [-0.230154, -0.119105] |
| switch_fee_050 | Equal-weight AI/Human | -94.184797 | -93.968395 | -0.216402 [-0.270079, -0.162725] |
| switch_fee_200 | AI | -94.359518 | -93.899090 | -0.460427 [-0.539027, -0.381828] |
| switch_fee_200 | Human | -96.173794 | -95.078618 | -1.095176 [-1.194034, -0.996318] |
| switch_fee_200 | Equal-weight AI/Human | -95.266656 | -94.488854 | -0.777802 [-0.850098, -0.705505] |

Every interval excludes zero in the unfavorable direction. This also holds for the equal-weight AI/Human objective used for development checkpoint selection, so it is not merely a tradeoff between starting regimes. The fee0.5 and fee2 gaps in that joint objective are about 0.216 and 0.778 respectively. These are conditional Monte Carlo comparisons, not estimates of training-seed variability or distance to a global optimum.

Intervals use a normal 90% paired path calculation. For the equal-weight mixture, the two start-specific differences are averaged within common random-seed path index before estimating the standard error, retaining covariance between starts. This is a post hoc diagnostic, not a new evaluation-based checkpoint selection. The original baseline was specified before this check. A broader exploratory compatible-policy comparison did not establish an additional aggregate failure for excitation1.5: a start-specific improvement from another policy trades off against AI-start performance, leaving the equal-weight difference unresolved.

## Findings supportable from these fitted policies

- Higher excitation (0.5 to 1.5) increases Human time from 0.95% to 73.61% for AI start and from 5.33% to 98.06% for Human start. Incident counts fall from 5.595 to 5.127 and 5.581 to 4.918. This includes the adaptation of separately trained policies; it does not mean stronger excitation intrinsically prevents incidents.
- Higher Human fixed cost (0.75 to 1.25) reduces Human time from 76.00% to 13.72% and 99.59% to 19.07%. Conditional Human effort rises from 0.731 to 0.973 and 0.623 to 0.862. Incidents increase from 5.054 to 6.202 and 4.926 to 6.130; burst probability increases from 36.67% to 57.45% and 33.52% to 56.47%.
- Longer timescale (0.5 to 2) reduces Human time from 62.11% to 22.29% and 98.06% to 31.01%, while terminal quality falls from 2.004 to 1.352 and 2.310 to 1.379. Kernel normalization preserves total infinite-horizon excitation mass, not necessarily mass realized before the finite horizon T=8.
- The crossed excitation/cost checks preserve the main directions for Human time and incident burden. Effort, switching and terminal quality have exceptions. At excitation1.5, higher Human cost increases terminal quality by about 0.133 (AI start) and 0.147 (Human start), despite more incidents. Do not claim uniformly lower quality with higher cost.
- Baseline event-aligned plots show greater takeover intensity and conditional effort after incidents and around clusters. These are descriptive selected-window associations. Takeover-aligned changes in regime are partly true by construction; none of these plots identifies a causal intervention effect.

## Wording and appendix qualifications

Use 'policies trained under a common fixed budget' or 'single-seed numerical comparative results', not 'all policies converged'. Confidence intervals are pointwise 90% evaluation-path Monte Carlo intervals conditional on the fitted policies, not uncertainty across training seeds. They do not cover optimization error and are not adjusted for multiple comparisons.

Do not rank raw objective levels across different cost coefficients as universal policy quality. The fee diagnostic above is legitimate because each comparison uses one common valuation.

The risk-selection appendix reconstructs unmitigated excitation by dividing by 1-effort and excludes effort >=0.999. Under high Human cost, this excludes 23.02% of AI-start and 16.86% of Human-start Human microsteps, versus about 0.18% and 0.12% at baseline. Its mean-risk panel is selection-sensitive; disclose these exclusions and avoid a strong threshold interpretation. Pre-takeover risk summaries are descriptive too.

Some generated 'conditional directional reversal' statements compare a crossed response with the one-factor baseline direction. Explicitly identify that reference and mark unresolved endpoints: AI-start excitation-to-effort at low Human cost has interval [-0.0198,0.0029]; AI-start Human-cost-to-switches at low excitation has interval [-0.0135,0.0115]. They do not establish a nonzero direction at those endpoints.

## Recommended reporting decision

The main excitation, Human-cost and timescale patterns can be reported with these single-seed/fixed-budget limitations and robustness exceptions. Keep the switch-fee findings exploratory and disclose the feasible-policy gap, or perform a targeted supplementary optimization check before relying on their exact behavioral response. Preserve the original fixed-budget results. Any further checkpoint selection should use development data; if the final evaluation has guided tuning, a fresh held-out evaluation set is appropriate once the procedure is fixed. Additional solver checks should be identified as supplementary if their budgets or initialization differ.

Suggested methods sentence:

> We use Hawkes-PPO with history filters as a numerical solver, training each changed configuration for 15,728,640 transitions under the original 0.01/0.05 discretization and reusing the original baseline. Results use one training seed and 4,096 evaluation paths per initial regime. The reported 90% intervals quantify conditional evaluation uncertainty; they do not establish convergence or robustness across training seeds.

Suggested limitation sentence:

> Six of twelve fresh fits pass the recorded stabilization diagnostic. In a post hoc cost-consistent check, both changed-fee fits are outperformed by retaining the baseline policy, so switch-fee comparative responses are treated as optimization-sensitive.
