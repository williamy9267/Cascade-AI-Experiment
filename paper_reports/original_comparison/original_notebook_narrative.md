# Cascade AI Experiment

This notebook specifies and reproduces a continuous-time AI/Human delegation experiment under controlled Hawkes risk. It reports a full-information switching HJB/DGM policy, Hawkes-PPO, fixed autonomous AI, an optimized fixed-Human HJB/DGM policy, and the filtered/unfiltered PPO, SAC, DDPG and CT-DDPG baselines.

The bundled checkpoints and evaluation paths reproduce the reported tables and figures without retraining. The training and simulation sections provide executable entry points for fresh GPU runs. All paths are relative to this repository.

**Recommendation notation:** $a^\star$ is the frozen nominal project controller; $\widehat a^{\mathrm{raw}}=a^\star+E$ is the raw AI recommendation; $\widehat a=\operatorname{clip}(\widehat a^{\mathrm{raw}},0,1)$ is the implemented AI action.

## Model, controls and information

The regime $I_t\in\{0,1\}$ denotes AI-assisted Human operation ($0$) or autonomous AI ($1$). The supervisor chooses
$$u_t=(a_t,e_t,\nu_t)\in[0,1]^2\times[0,4].$$
Here $a$ is the Human project action, $e$ is mitigation, and $\nu$ is the outgoing switching intensity. A switch count $J^{\mathrm{sw}}$ has intensity $\nu_t$, with
$$dI_t=(1-2I_{t-})\,dJ_t^{\mathrm{sw}}.$$
The effective project action and mitigation are
$$\alpha_t=(1-I_t)a_t+I_t\widehat a_t,\qquad
\bar e_t=(1-I_t)e_t+I_t\varepsilon,\qquad\varepsilon=0.01.$$
Predictable coefficients use pre-event values where appropriate.

All risk-event times are observed in both regimes. Hawkes-filtered RL receives
$$O_t=(t,X_t,I_t,Z_t,N_t^S,N_t^A,
\mathbf1_{\{I_t=1\}}\widehat a_t^{\mathrm{raw}}).$$
The raw recommendation is masked during Human operation. Neither the nominal map $a^\star$ nor the error $E$ is supplied separately to RL. The oracle knows the physical coefficients, nominal map and current $E$ in both regimes. The observation features do not assert Markov sufficiency for the partially observed supervisory problem.

## Hawkes memory and common numerical model

The target excitation kernel is
$$\Phi_{jq}(r,\bar e)=(1-\bar e)A_{jq}(1+2r)^{-3/2},\quad
\mu=\begin{pmatrix}0.35\\0.25\end{pmatrix},\quad
A=\begin{pmatrix}0.4&0.1\\0.1&0.4\end{pmatrix},$$
with rows/columns ordered $(S,A)$. Every simulator and benchmark uses the same nonnegative exponential approximation:
$$\widehat\psi(r)=\sum_{\ell=1}^{20}w_\ell e^{-\beta_\ell r},\quad
\beta_\ell=\ell/4,\quad
dZ_t^{\ell,j}=-\beta_\ell Z_t^{\ell,j}dt+dN_t^j,$$
$$\lambda_i^j(z,e)=\mu_j+(1-\bar e_i)
 \sum_{q\in\{S,A\}}A_{jq}\sum_{\ell=1}^{20}w_\ell z^{\ell,q},
\qquad L_i=\lambda_i^S+\lambda_i^A.$$
The weights minimize relative kernel error by nonnegative least squares on 1601 uniform ages in $[0,8]$ and 1600 geometric ages in $[10^{-5},8]$. Only five weights are nonzero; the oracle can therefore retain ten active coordinates, while Hawkes-RL receives all forty event-history filters. The kernel fit has audited RMS relative error 1.784% and maximum relative error 8.260% on $[0,8]$.

The policy receives filter states constructed from event times, not the true intensities or fitted excitation coefficients. Unfiltered RL uses zero filter coordinates while retaining the same network dimensions and other observations.

## Project and black-box recommendation dynamics

The project follows
$$dX_t=(\alpha_t-0.18X_t)dt+(0.16+0.04\alpha_t)dW_t^\circ
+\left(0.1+\frac{1.1L_t}{1+L_t}\right)dW_t^{AI}
-d\!\left(\sum_{\tau_n^S\le t}M_n^S\right),$$
where $L_t=\lambda_t^S+\lambda_t^A$ and fresh state marks satisfy $M_n^S\sim\mathcal U[0.10,0.45]$.

The nominal AI controller solves a project-only control problem:
$$dY_s=(b_s-0.18Y_s)ds+(0.16+0.04b_s)dW_s^\circ,$$
$$v(t,x)=\sup_{b_s\in[0,1]}\mathbb E_{t,x}\!\left[
 g(Y_T)+\int_t^T\left(f(Y_s)-1.5-b_s^2-25(0.16+0.04b_s)^2\right)ds\right].$$
A gated DGM network solves its HJB with the terminal condition $v(T,x)=g(x)$:
$$0=v_t+\sup_{b\in[0,1]}\left[(b-0.18x)v_x+
\tfrac12(0.16+0.04b)^2v_{xx}+f(x)-1.5-b^2-25(0.16+0.04b)^2\right].$$
The maximizing action defines the frozen nominal recommendation $a^\star(t,x)$. This optimization includes intrinsic project QV and excludes Hawkes risk, recommendation errors, mitigation and switching. Deployment uses an exported DGM action table with bilinear interpolation and the analytical affine-tail optimum outside the exported state range.

The delivered recommendation is
$$\widehat a_t^{\mathrm{raw}}=a^\star(t,X_t)+E_t,
\qquad\widehat a_t=\operatorname{clip}(\widehat a_t^{\mathrm{raw}},0,1),$$
$$dE_t=-2E_tdt+2s(L_t)dW_t^E-d\!\left(\sum_{\tau_n^A\le t}M_n^A\right),
\qquad s(L)=0.0125+\frac{0.0775L}{0.75+L},
\quad M_n^A\sim\mathcal U[0.35,0.85].$$
All three Brownian motions are independent. Marks are fresh draws independent of pre-event history. Error and risk dynamics continue in both regimes. Action events lower the raw recommendation; mean reversion recovers it toward the nominal controller, and elevated risk increases its uncertainty. There is no recommendation redraw or error reset at a regime switch.

## Supervisory objective and physical parameters

Let $U(x)=x+0.5\tanh(x-1)$, $f(x)=0.1U(x)$ and $g(x)=1.2U(x)$. Operating costs are
$$c_0(a,e)=3.25+0.75a^2+1.25e^2,
\qquad c_1(\widehat a)=1.5+\widehat a^2.$$
For observation-adapted admissible policies, the objective is
$$J(\pi)=\mathbb E^\pi\!\left[g(X_T)+\int_0^T
\left(f(X_t)-c_{I_t}-\frac\kappa2\nu_t^2\right)dt
-\frac\eta2[X]_T-KJ_T^{\mathrm{sw}}\right],$$
with $\eta=50$, $\kappa=0.30$ and $K=0.20$. Higher objective is better. Realized quadratic variation is
$$[X]_T=\int_0^T\left[(0.16+0.04\alpha_t)^2+
\left(0.1+\frac{1.1L_t}{1+L_t}\right)^2\right]dt
+\sum_{\tau_n^S\le T}(M_n^S)^2.$$
Action-corruption events affect recommendations and subsequent dynamics but do not directly jump $X$.

| Parameter | Choice |
|---|---|
| Horizon and initial state | $T=8$; $X_0=E_0=Z_0=N_0^S=N_0^A=0$ |
| Initial regimes | AI and Human evaluated separately; training episodes equally balanced |
| Control bounds | $a,e\in[0,1]$, $\nu\in[0,4]$ |
| AI mitigation | $\varepsilon=0.01$ |
| Project mean reversion | $0.18$ |
| Project diffusion | $\sigma(\alpha)=0.16+0.04\alpha$ |
| Added risk diffusion | $\gamma(L)=0.1+1.1L/(1+L)$ |
| Error reversion and diffusion | $2$ and $2s(L)$ |
| State/action marks | Uniform on $[0.10,0.45]$ / $[0.35,0.85]$ |
| Baselines and excitation | $\mu=(0.35,0.25)$; $A_{SS}=A_{AA}=0.4$, $A_{SA}=A_{AS}=0.1$ |
| Target kernel | $(1+2r)^{-3/2}$, multiplied by $(1-\bar e)A_{jq}$ |
| Filter rates | $\beta_\ell=\ell/4$, $\ell=1,\ldots,20$; weights shown above |
| Human cost | $3.25+0.75a^2+1.25e^2$ |
| AI consulting/implementation cost | $1.5+\widehat a^2$ |
| Running and terminal reward | $0.1x+0.05\tanh(x-1)$ and $1.2x+0.6\tanh(x-1)$ |
| QV, intensity, switch cost | $25[X]_T$, $0.15\int\nu_t^2dt$, $0.20$ per switch |
| Decision / simulation interval | $0.05$ / $0.01$ |
| Risk / switching proposal rate | $32$ per risk channel / $4$; capacity 10 candidates per channel per microstep |

Simulation freezes coefficients within microsteps and integrates linear decay exponentially. Poisson thinning uses shared candidate streams across policies; proposal-bound or capacity violations invalidate a run. Controls are held for a decision interval. Switches take effect at microstep endpoints, so committed Human controls can become active within an interval. Recommendations update every microstep.

## Numerical benchmarks

**Full-information switching oracle.** Two regime-specific gated DGM networks approximate $V_i(t,x,z,\zeta)$, where $\zeta=E$. With $\alpha_0=a$, $\alpha_1=\operatorname{clip}(a^\star(t,x)+\zeta,0,1)$ and $(\mathbf e^j)^{\ell,q}=\mathbf1_{\{q=j\}}$, the continuous generator excluding switching is
$$\begin{aligned}
\mathcal L_i^{a,e}F={}&(\alpha_i-0.18x)F_x-2\zeta F_\zeta
-\sum_{\ell,j}\beta_\ell z^{\ell,j}F_{z^{\ell,j}}
+\tfrac12[\sigma(\alpha_i)^2+\gamma(L_i)^2]F_{xx}+2s(L_i)^2F_{\zeta\zeta}\\
&+\lambda_i^S\mathbb E_{M^S}[F(t,x-M^S,z+\mathbf e^S,\zeta)-F(t,x,z,\zeta)]\\
&+\lambda_i^A\mathbb E_{M^A}[F(t,x,z+\mathbf e^A,\zeta-M^A)-F(t,x,z,\zeta)].
\end{aligned}$$
It solves
$$0=\partial_tV_i+\sup_{a,e,\nu}\{\mathcal L_i^{a,e}V_i+f-c_i
-25[\sigma(\alpha_i)^2+\gamma(L_i)^2+\lambda_i^S\mathbb E[(M^S)^2]]
+\nu(V_{1-i}-V_i-0.20)-0.15\nu^2\},\quad V_i(T)=g.$$
Here $\mathbb E[(M^S)^2]=0.0858333333333$. The switching optimizer is
$$\nu_i^*=\operatorname{clip}\left(\frac{V_{1-i}-V_i-0.20}{0.30},0,4\right).$$
Human project action is optimized analytically over the quadratic Hamiltonian. Mitigation uses the grid $0,0.1,\ldots,1$ and local refinements $0.05,0.025,0.0125$. Each DGM network has width 64 and one gated block, with an exact terminal-condition ansatz. Training completes 6,000 updates of batch 512; selection uses separate development paths. The selected oracle checkpoint is update 3,000.

**Optimized fixed Human.** Set $I\equiv0$ and $\nu\equiv0$, optimize $a,e$ by a DGM HJB on $(t,x,z)$, and retain both risk channels. Error $E$ is unnecessary because the policy never delegates to AI. A width-64 one-block network trains for 6,000 updates of batch 512; the selected checkpoint is update 2,000.

**Fixed autonomous AI.** Set $I\equiv1$, $\nu\equiv0$, implement $\widehat a$, and retain automatic mitigation $0.01$. Evaluate the full supervisory objective with all physical risks and costs.

DGM policies are numerical approximations. Reported outcomes are simulated policy returns, not certified optimal values or raw neural-network predictions.

## Hawkes-PPO and additional RL methods

Hawkes-PPO has independent actor and value networks for the current regime, each with two width-128 SiLU hidden layers. The actor defines a diagonal Gaussian latent action followed by a tanh/affine transformation into $(a,e,\nu)$. Gaussian mean deployment is deterministic conditional on observations; switches remain stochastic at intensity $\nu$.

The training procedure is:
1. Initialize 1,024 parallel environments, with 512 assigned to each starting regime. Reset each completed episode to its assigned regime.
2. Form the public observation and sample controls from the actor for the current regime. Advance one decision interval and update each event filter by exponential decay plus observed event increments.
3. Collect 32 decisions per environment. Form terminal-masked GAE with discount 1 and parameter 0.95; bootstrap through the next regime's value network after a switch.
4. Standardize rollout advantages. Apply four PPO epochs with minibatches of 4,096, clipping parameter 0.2, value loss coefficient 0.5 and latent-Gaussian entropy coefficient 0.003. Rewards are divided by 50 during training.
5. Repeat for 480 rollouts, totaling 15,728,640 environment transitions. Actor/value learning rates begin at $3\times10^{-4}$ and $5\times10^{-4}$, remain constant through 3,932,160 transitions, and decay by a cosine schedule to one tenth by 11,796,480.
6. Select the policy by the equally weighted mean development return from both starting regimes. Evaluate the selected policy using fresh paths.

The initial deterministic switching mean is $0.1$ in each regime. PPO's selected checkpoint uses the full stated budget.

PPO, SAC, DDPG and CT-DDPG are each trained with and without the same filters, using the same transition budget and regime-specific networks. SAC uses twin action-value critics and learned entropy temperature; DDPG uses a deterministic actor and action-value critic. CT-DDPG uses value and centered advantage-rate networks with integrated martingale residuals. All RL methods learn from their own ordinary simulator interactions. Shared transition budgets do not imply equal optimizer-update counts or wall times. The detailed current configurations are included in `metadata/training_budgets.json` and the corresponding modules.

## Reproducible training and evaluation

The complete training pipeline first solves and exports the project-only DGM recommender, then trains the two HJB benchmarks and eight RL variants. Independent fits run in separate processes with batched CUDA simulation; `--jobs 2` is the default concurrency on a 12 GB GPU. Fresh outputs are written under `runs/`, separate from the frozen `checkpoints/` and `data/` used in this report.

Set `RUN_TRAINING=True` to launch the full prescribed training budget. Exact training outcomes can vary with software and GPU arithmetic; the bundled artifacts define the reported results.

Each reported mean uses 4,096 evaluation paths per compatible starting regime, with common Brownian and Poisson streams across methods. The 90% confidence interval is $\bar y\pm1.644853627\,s_y/\sqrt{4096}$. It measures simulation uncertainty conditional on the selected fitted policy, not variability across training seeds. Fixed AI starts in AI; fixed Human starts in Human.

The volatility statistic is $\mathbb E[\sqrt{[X]_T/T}]$, computed pathwise before averaging. Terminal project state is $\mathbb E[X_T]$.

Set `RUN_EVALUATION=True` to simulate policies again. `CHECKPOINT_SOURCE="runs"` evaluates a completed fresh training pipeline; the default evaluates the bundled policies. GPU batch size is the number of evaluation paths.

## Reported comparison

The table includes every RL variant. The figure focuses on the full-information oracle, Hawkes-PPO, pure AI and optimized fixed Human.

Hawkes-PPO has the highest evaluated mean objective among the RL methods from both starts. Relative to the corresponding fixed-regime benchmark, its objective improves by 4.520 from AI and 1.351 from Human, while trailing the full-information DGM policy by 0.346 and 0.446. Fixed Human has lower volatility and a higher terminal state, but incurs greater operating cost. The comparison concerns selected fits under a finite transition budget and does not establish an asymptotic algorithm ranking.

## Selected Hawkes-PPO path

The illustration uses batch seed **814000000**, batch size **4096**, zero-based lane **3753**. It contains four regime switches at **1.46, 3.88, 4.94 and 7.25**. This path was selected for illustrating the control mechanism; aggregate performance is described by the independent evaluation above.

The first row shows project state, accrued net reward plus $g(X_t)$, Hawkes risk intensities, and realized QV. The second shows regime, outgoing switching intensity, implemented project action, and Human mitigation. The action panel uses $a_t$ in Human mode and $\widehat a_t$ in AI mode. Dashed vertical lines mark regime switches; event markers are discrete. Controls are shown as implemented, without artificial smoothing.

During AI operation, state-risk events raise intensity and QV, lower the path score and precede increased takeover intensity. During the illustrated event-free Human spells, mitigation falls and the intensity of returning to AI rises as event history decays. A switching intensity does not impose a deterministic switching threshold.

Here the accumulated score component is
$$R_t=\int_0^t\bigl(f(X_s)-c_{I_s}-0.15\nu_s^2\bigr)ds
-0.20J_t^{\mathrm{sw}}-25[X]_t,$$
so the plotted score is $R_t+g(X_t)$ and equals the realized objective at $T$.

The optional replay uses the packaged frozen Hawkes-PPO policy and the entire original GPU batch, preserving the lane identity and common random streams. It records every simulation microstep and checks that observation-only tracing leaves states, rewards and random-generator states unchanged. Replayed files are written under `runs/sample_path/`.

## Reproducibility checks and repository map

- `cascade_ai/`: portable simulator, kernel, DGM solvers, RL learners, evaluation, plotting and replay.
- `checkpoints/`: selected trained networks and the DGM-derived nominal action table.
- `data/evaluation/`: individual held-out path outcomes and aggregate statistics.
- `data/sample_path/`: the selected dense trace, event/switch records and diagnostics.
- `figures/`: publication PNGs with the recommendation labels used in this notebook.
- `metadata/`: physical/training configurations, checksums and verification receipts.
- `runs/`: generated training, simulation and smoke-test outputs; excluded from Git.

Run `python -m unittest discover -s tests -v` for the packaged consistency checks. See `README.md` for installation and command-line workflows.