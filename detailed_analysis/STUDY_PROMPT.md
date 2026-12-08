# Detailed analysis: user study prompt

## INTENTION

Study what our proposed model implies about human oversight: when intervention is worthwhile, how much effort to use, and how these decisions change with incident dynamics and costs.

Use PPO as the numerical solver. The contribution is the model and its insights, not an improvement to RL.

## SETUP

Use the original experiment as the baseline:
```
λ_i(t) = μ_i + (1 − ẽ_t)H_i(t).
```

Keep μ fixed and independent of effort. Effort affects only excitation.

Use the existing policy architecture, training procedure, and five training seeds. Reuse compatible baseline results and retrain the policy for each changed configuration.

Vary one factor at a time:

1. Excitation strength:
   Multiply A by {0.5, 1, 1.5}.

2. Decay timescale:
   Use τ ∈ {0.5, 1, 2}, with
   K_τ(u) = K_0(u/τ)/τ.
   This changes the timescale while preserving integrated excitation
   strength.

3. Human fixed operating cost:
   Multiply its baseline coefficient by {0.75, 1, 1.25}.
   Keep action and effort costs unchanged.

4. Per-switch fee:
   Multiply its baseline coefficient by {0.5, 1, 2}.
   Keep the quadratic switching-rate penalty unchanged.

Hold all other settings fixed.

## PURPOSE AND EXPERIMENT FLOW

### Experiment 1 — Comparative statics

Determine how each parameter changes human involvement, mitigation
effort, switching, incidents, and project outcomes.

The question is how the approximately optimized supervision strategy
adapts to the modeled environment.

### Experiment 2 — Interpret the decisions

Use the same evaluation trajectories to show:

- When the policy takes back control.
- How supervision and effort change around incident clusters.
- Whether objective improvements come from lower oversight costs,
  better project outcomes, or a different balance of cost and risk.

Include aggregate event-aligned plots and reward/cost decomposition.
Treat event-aligned patterns as descriptive.

### Experiment 3 — Robustness

Combine excitation multipliers {0.5, 1.5} with human-cost multipliers
{0.75, 1.25}, giving four additional configurations.

Retrain under each configuration. Test whether the patterns from
Experiment 1 persist when risk and oversight cost change together,
and identify any reversals or boundaries.

## DESIRED OUTCOME

Produce:

1. Parameter-response plots with uncertainty across training seeds.
2. A table reporting human time, effort, switches, incident counts,
   burst probability, terminal project quality, and objective value.
3. Plots explaining supervision around incidents.
4. A short interpretation of which findings persist under the
   robustness checks.

The scientific outcome should explain how incident dynamics and costs
shape supervision within this model. Report clear trends, uncertain
effects, and exceptions without requiring a predetermined direction.

When cost coefficients differ, interpret the changes in decisions and
physical outcomes; do not treat raw objective differences as evidence
that one policy is universally better.
