# Conditional interpretation of the oversight study

**Recorded study protocol:** 15,728,640 declared training transitions per configuration; actual completed transitions 15,728,640; selected checkpoint transitions 14,942,208–15,728,640; simulation step 0.01, decision interval 0.05 (800 microsteps and 160 decisions per horizon).

Each configuration uses one trained PPO seed. The policy is an approximate numerical solution, and the findings describe this model and these fitted policies.

All intervals below are 90% Monte Carlo intervals across evaluation paths, conditional on the fitted policies. They do not quantify training-seed variability, optimization error, or model uncertainty. Contrasts pair the common-random-number evaluation paths; no multiple-comparison adjustment is made.

## One-factor responses

The following high-minus-low contrasts summarize endpoints. Consult parameter-response plots for intermediate values and nonmonotonic patterns.

### Excitation multiplier

- AI start — Human time (%): +72.7 [+72.1, +73.2] (increase); Effort during Human time: -0.0509 [-0.0618, -0.0401] (decrease); Switches / path: +0.951 [+0.928, +0.974] (increase); All incidents / path: -0.467 [-0.497, -0.438] (decrease); Burst probability: -0.0728 [-0.0819, -0.0636] (decrease); Terminal project quality X(T): +0.713 [+0.703, +0.723] (increase).
- Human start — Human time (%): +92.7 [+92.5, +93] (increase); Effort during Human time: +0.18 [+0.171, +0.189] (increase); Switches / path: -1.2 [-1.23, -1.17] (decrease); All incidents / path: -0.663 [-0.691, -0.635] (decrease); Burst probability: -0.118 [-0.127, -0.11] (decrease); Terminal project quality X(T): +0.834 [+0.825, +0.843] (increase).

### Kernel timescale τ

- AI start — Human time (%): -39.8 [-40.6, -39] (decrease); Effort during Human time: +0.147 [+0.143, +0.15] (increase); Switches / path: -0.107 [-0.135, -0.079] (decrease); All incidents / path: +0.357 [+0.328, +0.386] (increase); Burst probability: +0.0574 [+0.0477, +0.067] (increase); Terminal project quality X(T): -0.652 [-0.663, -0.64] (decrease).
- Human start — Human time (%): -67 [-67.8, -66.3] (decrease); Effort during Human time: +0.204 [+0.201, +0.208] (increase); Switches / path: +1.79 [+1.76, +1.81] (increase); All incidents / path: +0.666 [+0.639, +0.693] (increase); Burst probability: +0.135 [+0.125, +0.144] (increase); Terminal project quality X(T): -0.932 [-0.941, -0.922] (decrease).

### Human fixed-cost multiplier

- AI start — Human time (%): -62.3 [-62.9, -61.6] (decrease); Effort during Human time: +0.242 [+0.237, +0.246] (increase); Switches / path: -0.137 [-0.171, -0.104] (decrease); All incidents / path: +1.15 [+1.11, +1.18] (increase); Burst probability: +0.208 [+0.197, +0.218] (increase); Terminal project quality X(T): -0.52 [-0.531, -0.509] (decrease).
- Human start — Human time (%): -80.5 [-81, -80] (decrease); Effort during Human time: +0.239 [+0.234, +0.243] (increase); Switches / path: +2.02 [+1.98, +2.05] (increase); All incidents / path: +1.2 [+1.17, +1.24] (increase); Burst probability: +0.229 [+0.219, +0.24] (increase); Terminal project quality X(T): -0.601 [-0.611, -0.591] (decrease).

### Per-switch fee multiplier

- AI start — Human time (%): -2.35 [-2.85, -1.86] (decrease); Effort during Human time: -0.0266 [-0.0293, -0.0238] (decrease); Switches / path: -0.437 [-0.457, -0.417] (decrease); All incidents / path: +0.093 [+0.0783, +0.108] (increase); Burst probability: +0.0161 [+0.0109, +0.0213] (increase); Terminal project quality X(T): +0.21 [+0.2, +0.221] (increase).
- Human start — Human time (%): +24.4 [+23.6, +25.2] (increase); Effort during Human time: -0.1 [-0.103, -0.0973] (decrease); Switches / path: -1.26 [-1.3, -1.23] (decrease); All incidents / path: -0.223 [-0.243, -0.204] (decrease); Burst probability: -0.0571 [-0.0643, -0.05] (decrease); Terminal project quality X(T): +0.548 [+0.537, +0.56] (increase).

## Crossed robustness checks

Persistence here means the conditional endpoint contrasts have the same direction at both crossed settings. An interval overlapping zero is reported as unresolved, not as evidence of no effect.

- Excitation multiplier, AI start, Human time (%): increase persists at both crossed settings (other multiplier 0.75: +84.1 [+83.7, +84.5]; other multiplier 1.25: +63.6 [+62.9, +64.2]).
- Excitation multiplier, AI start, Effort during Human time: a conditional directional reversal occurs (other multiplier 0.75: -0.00844 [-0.0198, +0.0029]; other multiplier 1.25: +0.162 [+0.143, +0.18]).
- Excitation multiplier, AI start, Switches / path: increase persists at both crossed settings (other multiplier 0.75: +1 [+0.985, +1.02]; other multiplier 1.25: +1.45 [+1.42, +1.48]).
- Excitation multiplier, AI start, All incidents / path: decrease persists at both crossed settings (other multiplier 0.75: -0.594 [-0.623, -0.566]; other multiplier 1.25: -0.345 [-0.376, -0.313]).
- Excitation multiplier, AI start, Burst probability: decrease persists at both crossed settings (other multiplier 0.75: -0.103 [-0.112, -0.094]; other multiplier 1.25: -0.0342 [-0.0439, -0.0245]).
- Excitation multiplier, AI start, Terminal project quality X(T): increase persists at both crossed settings (other multiplier 0.75: +0.617 [+0.608, +0.626]; other multiplier 1.25: +0.758 [+0.746, +0.769]).
- Excitation multiplier, Human start, Human time (%): increase persists at both crossed settings (other multiplier 0.75: +86 [+85.6, +86.4]; other multiplier 1.25: +70.2 [+69.6, +70.8]).
- Excitation multiplier, Human start, Effort during Human time: increase persists at both crossed settings (other multiplier 0.75: +0.101 [+0.0944, +0.107]; other multiplier 1.25: +0.409 [+0.402, +0.415]).
- Excitation multiplier, Human start, Switches / path: a conditional directional reversal occurs (other multiplier 0.75: -1.14 [-1.16, -1.13]; other multiplier 1.25: +0.605 [+0.565, +0.646]).
- Excitation multiplier, Human start, All incidents / path: decrease persists at both crossed settings (other multiplier 0.75: -0.61 [-0.637, -0.584]; other multiplier 1.25: -0.437 [-0.468, -0.406]).
- Excitation multiplier, Human start, Burst probability: decrease persists at both crossed settings (other multiplier 0.75: -0.111 [-0.119, -0.102]; other multiplier 1.25: -0.0562 [-0.0658, -0.0465]).
- Excitation multiplier, Human start, Terminal project quality X(T): increase persists at both crossed settings (other multiplier 0.75: +0.645 [+0.637, +0.653]; other multiplier 1.25: +0.826 [+0.814, +0.837]).
- Human fixed-cost multiplier, AI start, Human time (%): decrease persists at both crossed settings (other multiplier 0.5: -1.93 [-2.13, -1.74]; other multiplier 1.5: -22.5 [-23.1, -21.8]).
- Human fixed-cost multiplier, AI start, Effort during Human time: a conditional directional reversal occurs (other multiplier 0.5: -0.0388 [-0.0568, -0.0208]; other multiplier 1.5: +0.131 [+0.127, +0.135]).
- Human fixed-cost multiplier, AI start, Switches / path: a conditional directional reversal occurs (other multiplier 0.5: -0.000977 [-0.0135, +0.0115]; other multiplier 1.5: +0.443 [+0.414, +0.473]).
- Human fixed-cost multiplier, AI start, All incidents / path: increase persists at both crossed settings (other multiplier 0.5: +0.0261 [+0.0206, +0.0316]; other multiplier 1.5: +0.276 [+0.258, +0.293]).
- Human fixed-cost multiplier, AI start, Burst probability: increase persists at both crossed settings (other multiplier 0.5: +0.00195 [+0.000684, +0.00322]; other multiplier 1.5: +0.0708 [+0.0639, +0.0777]).
- Human fixed-cost multiplier, AI start, Terminal project quality X(T): a conditional directional reversal occurs (other multiplier 0.5: -0.00815 [-0.00972, -0.00659]; other multiplier 1.5: +0.133 [+0.126, +0.139]).
- Human fixed-cost multiplier, Human start, Human time (%): decrease persists at both crossed settings (other multiplier 0.5: -9.37 [-9.75, -8.98]; other multiplier 1.5: -25.1 [-25.8, -24.5]).
- Human fixed-cost multiplier, Human start, Effort during Human time: a conditional directional reversal occurs (other multiplier 0.5: -0.19 [-0.197, -0.183]; other multiplier 1.5: +0.118 [+0.115, +0.121]).
- Human fixed-cost multiplier, Human start, Switches / path: increase persists at both crossed settings (other multiplier 0.5: +0.132 [+0.111, +0.153]; other multiplier 1.5: +1.88 [+1.85, +1.92]).
- Human fixed-cost multiplier, Human start, All incidents / path: increase persists at both crossed settings (other multiplier 0.5: +0.0908 [+0.0798, +0.102]; other multiplier 1.5: +0.264 [+0.247, +0.281]).
- Human fixed-cost multiplier, Human start, Burst probability: increase persists at both crossed settings (other multiplier 0.5: +0.0127 [+0.00971, +0.0157]; other multiplier 1.5: +0.0671 [+0.0603, +0.074]).
- Human fixed-cost multiplier, Human start, Terminal project quality X(T): a conditional directional reversal occurs (other multiplier 0.5: -0.0333 [-0.0358, -0.0308]; other multiplier 1.5: +0.147 [+0.14, +0.154]).

## Interpretation limits and mechanisms

The decomposition shows running and terminal benefits alongside Human fixed, action and effort costs, AI costs, switching-rate costs, switch fees, and continuous/jump risk penalties. A difference in net value can reflect several offsetting components. Check decomposition.csv before assigning an economic mechanism.

When cost coefficients differ, emphasize changes in decisions and physical outcomes. Raw objectives evaluated under different coefficients are not a universal ranking of policy quality.

Incident and takeover plots are descriptive. Cluster onsets use subsequent incidents for retrospective selection; this introduces selection and does not identify a causal policy response. Complete event windows exclude events near the horizon boundaries, and only paths with an eligible anchor enter those curves. Anchors are separated by at least twice the alignment window within a path; retained windows are averaged within path before aggregating.

A displayed takeover intensity is conditional on AI operation and concerns the stochastic switching rate. It is distinct from a realized takeover. Human effort is the pooled effort exposure divided by Human time; an undefined ratio means there was no Human exposure.


## Training and baseline provenance

This study reuses the original filtered Hawkes-PPO baseline policy and fits the other twelve configurations at the original numerical grid and fixed training budget. Every fit completes 15,728,640 transitions; selected checkpoint counts range from 14,942,208 to 15,728,640. The finite training budget and development-checkpoint selection do not certify convergence or global optimality. A single training seed cannot quantify optimization variability.

The recorded training summary contains 13 configuration rows; detailed diagnostics and checkpoint counts are copied to appendix_training.csv. Stability diagnostics, when present, are descriptive and are not a prerequisite for retaining fixed-budget results.

Of 12 newly trained fits with a recorded stability flag, 6 passed that diagnostic and 6 did not. A passed flag is an empirical plateau diagnostic, not proof of an optimal policy; failed or missing flags should be reviewed alongside development trajectories.

Baseline reproduction receipt status: `passed`. Full checks and tolerances are saved in baseline_reproduction.json.
