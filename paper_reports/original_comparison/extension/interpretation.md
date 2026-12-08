## Additional-budget PPO stability diagnostic

Both PPO variants continued from 15,728,640 to 19,660,800 transitions (an equal additional 3,932,160). The original simulator grid, policy architecture, training seed, Adam state, simulator state and RNG streams were preserved. Effective actor/critic learning rates stayed at 0.00003/0.00005; no rate restart or hyperparameter search was used. Original matched-budget checkpoints, evaluation arrays and main tables remain unchanged.

Selection uses the maximum equal-weight AI/Human development objective over the original and extended checkpoints. Evaluation uses 4,096 common paths per initial regime, seed 783000000. Positive paired gains favor the selected extended fit. Intervals are 90% Monte Carlo intervals conditional on these fits, not uncertainty across training seeds.

| Method | Start | Original objective | Selected extended objective | Paired gain [90% CI] | Selected transitions |
|---|---|---:|---:|---:|---:|
| PPO | AI | -94.954 | -94.931 | +0.023 [-0.009, +0.055] | 18,874,368 |
| PPO | Human | -97.219 | -96.827 | +0.392 [+0.334, +0.449] | 18,874,368 |
| Hawkes-PPO | AI | -93.608 | -93.527 | +0.081 [+0.041, +0.121] | 18,874,368 |
| Hawkes-PPO | Human | -94.676 | -94.488 | +0.188 [+0.133, +0.243] | 18,874,368 |

Last-five development checks are descriptive stabilization diagnostics. Objective limits are a range below 0.15 for the equal-start mean and below 0.20 for each start. Behavioral range limits are 0.02 for human fraction, 0.02 for conditional human effort, 0.10 switches, 0.15 incidents, and 0.03 terminal state. Two consecutive passing windows support empirical stability; they do not establish global optimality.

- PPO: final objective ranges are 0.2300 (equal-start), 0.0970 (AI), 0.3645 (Human); final objective window passes: False; full objective-and-behavior window passes: False; consecutive passing windows: 0.
- Hawkes-PPO: final objective ranges are 0.1432 (equal-start), 0.1235 (AI), 0.1629 (Human); final objective window passes: True; full objective-and-behavior window passes: False; consecutive passing windows: 0.

The study remains a finite-budget, single-training-seed comparison. SAC/DDPG replay contents and CT-DDPG optimizer/RNG state are absent from their bundled best checkpoints; this appendix does not extend those methods or change their matched-budget reported results.


The extension produces modest objective gains, with the clearest improvement for PPO from Human start. The Hawkes-PPO gains remain positive in both starts under paired simulation uncertainty. Its advantage over unfiltered PPO remains in this single-seed sensitivity check. However, neither training trajectory satisfies the combined objective-and-behavior stability diagnostic at the new budget. This appendix is evidence of remaining optimization sensitivity, not a convergence certificate.

For the selected Hawkes-PPO policy, human time falls from 46.44% to 42.52% when starting in AI and from 58.42% to 50.17% when starting in Human. Mean switches rise from 1.457 to 1.591 and from 2.013 to 2.389; mean incidents rise from 5.396 to 5.470 and from 5.283 to 5.396. Terminal state changes from 1.811 to 1.790 and from 1.879 to 1.826. Thus the objective gain accompanies less oversight and somewhat greater incident exposure rather than uniformly improved physical outcomes. These are paired fitted-policy descriptions within the original cost model, not causal effects of training time.
