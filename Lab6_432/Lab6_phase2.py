"""
ECEN 432 - Lab 6: Phase 2 - Automated Calibration Algorithms
=============================================================
4-stage pipeline ADC, 2b/stage, no redundancy.

Calibration knobs (16 total)
-----------------------------
  comp_knobs : (4, 3)  additive offset correction per comparator  [V]
  gain_knobs : (4,)    multiplicative gain correction per stage    [V/V]

All four algorithms start from theta = 0 (uncalibrated) and face the same
randomly-drawn comparator offsets and gain errors (fair comparison).

Algorithms
----------
  1. LMS / Gradient Descent  -- SPSA gradient ascent (normalised step)
  2. AI-Loops + PTS           -- Bank of lightweight MLPs selected via
                                 Parallel Thompson Sampling (Beta-Bernoulli)
  3. Reinforcement Learning   -- Evolutionary Strategy with antithetic sampling
  4. Agentic AI               -- 5 cooperative SPSA agents, one per subspace

Key hyperparameter insight
--------------------------
  SNDR is measured in dB (~30-50 dB range), so raw SPSA gradient estimates
  can be O(100 dB/V).  All gradient-based methods use a NORMALISED gradient
  direction with a physically-meaningful decaying step (mV/iteration) to
  prevent overshoot and divergence.

Output
------
  phase2_calibration.png  -- SNDR vs. iteration for all four algorithms
"""

import numpy as np
import matplotlib.pyplot as plt
import os, time

# ================================================================
#  PIPELINE ADC MODEL  (self-contained copy from Phase 1)
# ================================================================
VREF       = 1.0
N_STAGES   = 4
BITS_STAGE = 2
STAGE_GAIN = float(2 ** BITS_STAGE)   # = 4
N_COMP     = 3

N_SAMPLES      = 4096
INPUT_FREQ_BIN = 97
INPUT_AMP      = 0.9

BASE_THRESH = np.array([-VREF / 2.0, 0.0, VREF / 2.0])
DAC_LEVELS  = np.array([-3*VREF/4, -VREF/4, VREF/4, 3*VREF/4])


def flash_2bit(vin, thresholds):
    return np.sum(vin[:, None] > thresholds[None, :], axis=1).astype(np.int32)


def pipeline_stage(vin, net_comp, net_gain):
    code    = flash_2bit(vin, BASE_THRESH + net_comp)
    vdac    = DAC_LEVELS[code]
    residue = (vin - vdac) * STAGE_GAIN * (1.0 + net_gain)
    return code, residue


def pipeline_adc(vin, comp_offsets, gain_errors,
                 comp_knobs=None, gain_knobs=None):
    if comp_knobs is None: comp_knobs = np.zeros_like(comp_offsets)
    if gain_knobs is None: gain_knobs = np.zeros_like(gain_errors)
    buf = vin.copy()
    all_codes = np.zeros((N_STAGES, len(vin)), dtype=np.int32)
    for s in range(N_STAGES):
        code, res = pipeline_stage(buf,
                                   comp_offsets[s] - comp_knobs[s],
                                   gain_errors[s]  - gain_knobs[s])
        all_codes[s] = code
        buf = np.clip(res, -VREF, VREF)
    weights = np.array([4**(N_STAGES-1-s) for s in range(N_STAGES)],
                       dtype=np.int64)
    return (all_codes.astype(np.int64) * weights[:, None]).sum(axis=0)


def compute_sndr(digital_out):
    half   = float(4**N_STAGES) / 2.0
    x      = (digital_out.astype(float) - half) / half
    window = np.hanning(len(x))
    mag    = np.abs(np.fft.rfft(x * window))
    power  = mag**2
    fund   = int(np.argmax(power[1:])) + 1
    lo, hi = max(1, fund - 3), min(len(power) - 1, fund + 3)
    P_sig  = float(np.sum(power[lo : hi + 1]))
    P_nd   = float(np.sum(power[1:])) - P_sig
    return 100.0 if P_nd <= 0.0 else 10.0 * np.log10(P_sig / P_nd)


def gen_sine():
    t = np.arange(N_SAMPLES, dtype=float)
    return INPUT_AMP * VREF * np.sin(2.0 * np.pi * INPUT_FREQ_BIN / N_SAMPLES * t)


# ================================================================
#  PHASE 2 GLOBAL SETUP
# ================================================================
N_ITER     = 100
N_KNOB     = N_STAGES * N_COMP + N_STAGES    # 12 + 4 = 16
OFFSET_STD = 0.030
GAIN_STD   = 0.030
SAVE_PATH  = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "phase2_calibration.png")

vin = gen_sine()

# Ideal (zero non-idealities) reference
SNDR_IDEAL = compute_sndr(
    pipeline_adc(vin, np.zeros((N_STAGES, N_COMP)), np.zeros(N_STAGES)))

# Fixed non-idealities shared by every algorithm
rng_ni        = np.random.RandomState(99)
FIXED_OFFSETS = rng_ni.normal(0.0, OFFSET_STD, (N_STAGES, N_COMP))
FIXED_GAINS   = rng_ni.normal(0.0, GAIN_STD,   N_STAGES)
SNDR_NO_CAL   = compute_sndr(pipeline_adc(vin, FIXED_OFFSETS, FIXED_GAINS))

print("=" * 62)
print("  ECEN 432  Lab 6  --  Phase 2: Calibration Algorithms")
print("=" * 62)
print(f"  Ideal SNDR      : {SNDR_IDEAL:.2f} dB")
print(f"  No-cal SNDR     : {SNDR_NO_CAL:.2f} dB")
print(f"  Gap to close    : {SNDR_IDEAL - SNDR_NO_CAL:.2f} dB in {N_ITER} iterations")
print(f"  Knob space      : {N_KNOB} parameters "
      f"({N_STAGES}x{N_COMP} comp offsets + {N_STAGES} gain corrections)")


# ================================================================
#  HELPERS
# ================================================================

def theta_to_knobs(theta):
    ck = theta[:N_STAGES * N_COMP].reshape(N_STAGES, N_COMP)
    gk = theta[N_STAGES * N_COMP:]
    return ck, gk


def eval_sndr(theta):
    ck, gk = theta_to_knobs(theta)
    return compute_sndr(pipeline_adc(vin, FIXED_OFFSETS, FIXED_GAINS, ck, gk))


def normalised_spsa_step(theta, c_k, delta, step_size):
    """
    SPSA gradient estimate -> normalised gradient direction -> fixed step.

    Rationale: SNDR is in dB, so raw gradient estimates are O(100 dB/V).
    Normalising to unit length and moving by a fixed step_size (in Volts)
    gives physically-interpretable, convergent updates independent of scale.
    """
    sndr_p = eval_sndr(theta + c_k * delta)
    sndr_m = eval_sndr(theta - c_k * delta)
    g_hat  = (sndr_p - sndr_m) / (2.0 * c_k) * delta  # raw gradient estimate
    g_norm = np.linalg.norm(g_hat) + 1e-9
    return theta + step_size * (g_hat / g_norm)         # normalised ascent


# ================================================================
#  ALGORITHM 1: LMS / Gradient Descent  (normalised SPSA)
# ================================================================
#
#  Classic SPSA but with a normalised gradient direction so the step is
#  expressed in physical Volts rather than raw dB/V units.
#
#    delta  ~ Rademacher(±1)  -- random simultaneous perturbation
#    g_hat  = (SNDR(θ+cδ) − SNDR(θ−cδ)) / (2c) · δ   -- gradient estimate
#    θ  <-  θ + s_k · g_hat / ||g_hat||               -- normalised ascent
#
#  s_k decays from step0 → ~step0/3 over N_ITER iterations (power-law).
#  2 ADC evaluations per iteration.

def run_lms(n_iter=N_ITER, seed=10):
    np.random.seed(seed)
    theta     = np.zeros(N_KNOB)
    sndr_hist = [eval_sndr(theta)]

    c0    = 0.012      # perturbation magnitude [V]
    step0 = 0.010      # initial step size [V]   (~10 mV/iter)
    gamma = 0.101      # SPSA perturbation decay exponent

    for k in range(n_iter):
        c_k    = c0 / (k + 1) ** gamma
        step_k = step0 / (k + 1) ** 0.25   # slow decay: 10 mV -> ~4 mV at k=100
        delta  = np.random.choice([-1.0, 1.0], size=N_KNOB)
        theta  = normalised_spsa_step(theta, c_k, delta, step_k)
        sndr_hist.append(eval_sndr(theta))

    return np.array(sndr_hist)


# ================================================================
#  ALGORITHM 2: AI-Loops + Parallel Thompson Sampling (PTS)
# ================================================================
#
#  From the lab manual:
#    - Bank of M lightweight MLPs.  Each predicts delta_theta given
#      the global error E_G and current parameter estimate theta.
#    - PTS maintains a Beta(alpha_m, beta_m) posterior over each module's
#      success probability.
#    - Each iteration:
#        1. Draw p_hat_m ~ Beta(alpha_m, beta_m) for all m.
#        2. Select top-Ns modules (highest p_hat_m).
#        3. Each selected module generates a candidate theta.
#        4. Commit to the candidate with highest SNDR.
#        5. alpha++ for winner, beta++ for others.
#        6. SGD update on the winning MLP.
#    - Step-size eta decays after a transient exploration phase.
#
#  MLP outputs are bounded via tanh to ±MLP_SCALE [V] to prevent
#  large initial perturbations from random weights.

MLP_SCALE = 0.07     # maximum delta_theta per MLP output [V]  (70 mV)


class MiniMLP:
    """2-layer numpy MLP: input = [E_G/50, theta/0.1], output = delta_theta."""
    def __init__(self, n_in, n_out, n_hidden=24, seed=0):
        rng     = np.random.RandomState(seed)
        self.W1 = rng.randn(n_hidden, n_in)  * 0.05
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.randn(n_out, n_hidden) * 0.05
        self.b2 = np.zeros(n_out)

    def predict(self, x):
        h   = np.tanh(self.W1 @ x + self.b1)
        out = self.W2 @ h + self.b2
        return np.tanh(out) * MLP_SCALE   # bound output to ±MLP_SCALE

    def sgd_step(self, x, target, lr=0.02):
        """Minimise ||predict(x) - target||^2 with one SGD step."""
        h    = np.tanh(self.W1 @ x + self.b1)
        raw  = self.W2 @ h + self.b2
        out  = np.tanh(raw) * MLP_SCALE
        # Gradient through the tanh output activation
        err  = out - target
        d_raw = err * MLP_SCALE * (1.0 - np.tanh(raw)**2)
        self.W2 -= lr * np.outer(d_raw, h)
        self.b2 -= lr * d_raw
        d_h  = (self.W2.T @ d_raw) * (1.0 - h**2)
        self.W1 -= lr * np.outer(d_h, x)
        self.b1 -= lr * d_h


def run_pts_ailoops(n_iter=N_ITER, M=8, Ns=4,
                    I_trans=30, gamma_eta=0.3, seed=20):
    """
    AI-Loops with Parallel Thompson Sampling.
      M        : total neural modules
      Ns       : subset size evaluated per iteration
      I_trans  : exploration phase length (eta = 1 throughout)
      gamma_eta: step-size decay constant after transient
    """
    np.random.seed(seed)
    N_IN  = 1 + N_KNOB
    nets  = [MiniMLP(N_IN, N_KNOB, n_hidden=24, seed=seed*100+m)
             for m in range(M)]

    alpha_ts = np.ones(M)    # Beta prior: uniform start
    beta_ts  = np.ones(M)

    theta     = np.zeros(N_KNOB)
    sndr_cur  = eval_sndr(theta)
    sndr_hist = [sndr_cur]

    for n in range(n_iter):
        # Step size: full during transient, decaying afterwards
        if n < I_trans:
            eta = 1.0
        else:
            eta = 1.0 / (gamma_eta * (n - I_trans + 1) + 1.0)
        eta = max(eta, 0.02)

        # Normalised input features
        E_G    = -sndr_cur
        x_feat = np.concatenate([[E_G / 50.0], theta / 0.1])

        # Thompson Sampling: sample from posteriors, choose top-Ns
        ts_draws = np.random.beta(alpha_ts, beta_ts)
        selected = np.argsort(ts_draws)[-Ns:]

        best_m, best_sndr, best_theta, best_delta = -1, -np.inf, theta.copy(), None

        for m in selected:
            delta_theta = nets[m].predict(x_feat)          # bounded ±MLP_SCALE
            theta_cand  = np.clip(theta + eta * delta_theta,
                                  -0.15, 0.15)             # hard clip for safety
            sndr_cand   = eval_sndr(theta_cand)
            if sndr_cand > best_sndr:
                best_sndr  = sndr_cand
                best_m     = m
                best_theta = theta_cand.copy()
                best_delta = delta_theta.copy()

        # Posterior update
        for m in selected:
            if m == best_m: alpha_ts[m] += 1
            else:           beta_ts[m]  += 1

        # Teach ALL selected modules toward the winning correction --
        # this gives more learning signal per iteration and speeds up
        # the convergence of the neural bank as a whole.
        for m in selected:
            nets[m].sgd_step(x_feat, best_delta, lr=0.03)

        theta    = best_theta
        sndr_cur = best_sndr
        sndr_hist.append(sndr_cur)

    return np.array(sndr_hist)


# ================================================================
#  ALGORITHM 3: Reinforcement Learning  (Evolutionary Strategy / ES)
# ================================================================
#
#  Treats calibration as a black-box bandit problem:
#    - Sample N_POP/2 perturbations eps ~ N(0, sigma_k^2 I)
#    - Also evaluate mirrored -eps (antithetic pairs): halves variance
#    - Normalised fitness weights w_i = (R_i - R_mean) / R_std
#    - ES gradient: g = sum(w_i * eps_i) / (N_POP * sigma_k)
#    - Update:      theta <- theta + lr * g
#
#  The fitness normalisation makes the update invariant to monotone
#  transformations of the reward (e.g., dB vs linear SNDR), giving
#  stable updates without manual gradient scaling.

def run_rl(n_iter=N_ITER, seed=30, N_POP=6):
    """
    Evolutionary Strategy with greedy acceptance and learning-rate decay.

    Two stability improvements over vanilla ES:
      1. Greedy acceptance: only commit the ES gradient step if SNDR improves.
         This eliminates the divergence that vanilla ES suffers when the
         exploration noise drives the parameters away from a good solution.
      2. Learning-rate decay: lr_k = lr / (1 + 0.04*k), so late-stage
         updates are smaller and the algorithm exploits rather than explores.

    The RL interpretation:
      State  : current theta (the policy parameter)
      Action : ES gradient step (computed from N_POP stochastic evaluations)
      Reward : SNDR(theta_new) - SNDR(theta_old)
      Policy update: accept action only if reward > 0  (greedy-epsilon, eps=0)
    """
    np.random.seed(seed)
    theta      = np.zeros(N_KNOB)
    theta_best = theta.copy()
    sigma0     = 0.020    # initial exploration noise [V]
    lr         = 0.028    # initial learning rate

    sndr_cur   = eval_sndr(theta)
    sndr_best  = sndr_cur
    sndr_hist  = [sndr_cur]

    for k in range(n_iter):
        # Anneal both exploration noise and learning rate
        sigma_k = max(sigma0 / np.sqrt(1.0 + 0.04 * k), 0.005)
        lr_k    = lr / (1.0 + 0.03 * k)

        # Antithetic pairs for low-variance gradient estimation
        half    = N_POP // 2
        eps_raw = [np.random.normal(0, sigma_k, N_KNOB) for _ in range(half)]
        eps_all = eps_raw + [-e for e in eps_raw]

        R     = np.array([eval_sndr(theta + e) for e in eps_all])
        R_std = R.std() + 1e-8
        w     = (R - R.mean()) / R_std

        g_es      = sum(w[i] * eps_all[i] for i in range(N_POP)) / (N_POP * sigma_k)
        theta_new = theta + lr_k * g_es

        # Greedy acceptance: commit only if performance improves
        sndr_new = eval_sndr(theta_new)
        if sndr_new >= sndr_cur:
            theta    = theta_new
            sndr_cur = sndr_new
            if sndr_cur > sndr_best:
                sndr_best  = sndr_cur
                theta_best = theta.copy()

        sndr_hist.append(sndr_cur)

    return np.array(sndr_hist)


# ================================================================
#  ALGORITHM 4: Agentic AI  (5 cooperative SPSA agents)
# ================================================================
#
#  The 16-knob space is partitioned among 5 specialised agents:
#    Agent 0  Stage 1 comparator offsets  knobs  0- 2
#    Agent 1  Stage 2 comparator offsets  knobs  3- 5
#    Agent 2  Stage 3 comparator offsets  knobs  6- 8
#    Agent 3  Stage 4 comparator offsets  knobs  9-11
#    Agent 4  All stage gain corrections  knobs 12-15
#
#  Each agent runs normalised SPSA on its local sub-vector but uses
#  the GLOBAL eval_sndr (the full ADC's SNDR) as the reward signal.
#  Agents act sequentially in round-robin (Gauss-Seidel update), which
#  typically converges faster than simultaneous Jacobi updates.
#
#  Key multi-agent property: each agent carries its own step schedule
#  and local iteration counter, so different subspaces adapt at their
#  own natural rate without interfering with each other.

class CalibAgent:
    """
    Specialised calibration agent that owns a subspace of theta.
    Uses normalised SPSA to ascend SNDR within its local subspace.
    """
    def __init__(self, name, indices, c0=0.012, step0=0.010):
        self.name  = name
        self.idx   = np.array(indices, dtype=int)
        self.c0    = c0
        self.step0 = step0
        self.k     = 0

    def step(self, theta_global, eval_fn):
        """
        One normalised-SPSA step in the local subspace.
        Returns an updated copy of theta_global.
        """
        self.k += 1
        c_k    = self.c0 / self.k ** 0.101
        step_k = self.step0 / self.k ** 0.25

        # Perturb only own subspace
        delta = np.random.choice([-1.0, 1.0], size=len(self.idx))
        th_p  = theta_global.copy(); th_p[self.idx] += c_k * delta
        th_m  = theta_global.copy(); th_m[self.idx] -= c_k * delta

        sndr_p = eval_fn(th_p)
        sndr_m = eval_fn(th_m)

        g      = (sndr_p - sndr_m) / (2.0 * c_k) * delta
        g_norm = np.linalg.norm(g) + 1e-9

        theta_new = theta_global.copy()
        theta_new[self.idx] = theta_global[self.idx] + step_k * (g / g_norm)
        return theta_new


def run_agentic(n_iter=N_ITER, seed=40):
    """
    5-agent cooperative calibration with round-robin SPSA updates.
    """
    np.random.seed(seed)

    agents = [
        CalibAgent("Stage1_Comp", list(range(0,  3))),
        CalibAgent("Stage2_Comp", list(range(3,  6))),
        CalibAgent("Stage3_Comp", list(range(6,  9))),
        CalibAgent("Stage4_Comp", list(range(9, 12))),
        CalibAgent("AllGains",    list(range(12, 16))),
    ]

    theta     = np.zeros(N_KNOB)
    sndr_hist = [eval_sndr(theta)]

    for _ in range(n_iter):
        for agent in agents:
            theta = agent.step(theta, eval_sndr)
        sndr_hist.append(eval_sndr(theta))

    return np.array(sndr_hist)


# ================================================================
#  RUN ALL ALGORITHMS
# ================================================================

# (label, short key, function)
alg_defs = [
    ("LMS / Gradient Descent (SPSA)",        "lms",     run_lms),
    ("AI-Loops + Parallel Thompson Sampling", "pts",     run_pts_ailoops),
    ("Reinforcement Learning (ES)",           "rl",      run_rl),
    ("Agentic AI (5 cooperative agents)",    "agentic", run_agentic),
]

DISPLAY = {key: label for label, key, fn in alg_defs}   # key -> display label
COLORS  = {"lms": "steelblue", "pts": "tomato",
           "rl":  "mediumseagreen", "agentic": "darkorange"}

results = {}
times   = {}

for label, key, fn in alg_defs:
    print(f"\nRunning: {label} ...", flush=True)
    t0           = time.perf_counter()
    results[key] = fn()
    elapsed      = time.perf_counter() - t0
    times[key]   = elapsed
    final        = results[key][-1]
    gain         = final - SNDR_NO_CAL
    print(f"  Final SNDR = {final:.2f} dB  ({gain:+.2f} dB vs no-cal)  [{elapsed:.1f}s]")


# ================================================================
#  PLOT: SNDR vs. ITERATIONS
# ================================================================
iters = np.arange(N_ITER + 1)

fig, ax = plt.subplots(figsize=(13, 7))

for label, key, _ in alg_defs:
    ax.plot(iters, results[key],
            lw=2.2, color=COLORS[key], label=label)

ax.axhline(SNDR_IDEAL,  color="black", ls="--", lw=1.6, alpha=0.85,
           label=f"Ideal SNDR  ({SNDR_IDEAL:.1f} dB)")
ax.axhline(SNDR_NO_CAL, color="gray",  ls=":",  lw=1.6, alpha=0.85,
           label=f"No-cal SNDR ({SNDR_NO_CAL:.1f} dB)")

# Annotate final dB value on the right margin
for _, key, _ in alg_defs:
    val = results[key][-1]
    ax.annotate(f"{val:.1f} dB",
                xy=(N_ITER, val),
                xytext=(N_ITER + 1.5, val),
                fontsize=9, color=COLORS[key], va="center", fontweight="bold")

ax.set_title(
    "Phase 2: Calibration Algorithm Comparison  --  SNDR vs. Iteration\n"
    f"4-Stage Pipeline ADC  |  2b/stage, no redundancy  |  "
    f"sigma_offset = {OFFSET_STD*1000:.0f} mV,  sigma_gain = {GAIN_STD*1000:.0f} mV/V",
    fontsize=12, fontweight="bold",
)
ax.set_xlabel("Calibration Iteration", fontsize=11)
ax.set_ylabel("SNDR  (dB)", fontsize=11)
ax.set_xlim(-1, N_ITER + 14)
ax.set_ylim(None, SNDR_IDEAL + 1.5)
ax.legend(fontsize=9.5, loc="lower right")
ax.grid(True, alpha=0.28)

plt.tight_layout()
plt.savefig(SAVE_PATH, dpi=150, bbox_inches="tight")
plt.show()
print(f"\nFigure saved -> {SAVE_PATH}")

# ================================================================
#  CONVERGENCE SUMMARY TABLE
# ================================================================
print("\n" + "=" * 70)
print(f"  {'Algorithm':<44}  {'@10':>6}  {'@50':>6}  {'Final':>6}")
print("=" * 70)
for _, key, _ in alg_defs:
    h = results[key]
    print(f"  {DISPLAY[key]:<44}  "
          f"{h[min(10, len(h)-1)]:>6.2f}  "
          f"{h[min(50, len(h)-1)]:>6.2f}  "
          f"{h[-1]:>6.2f} dB")
print("-" * 70)
print(f"  {'Ideal':<44}  {'':>6}  {'':>6}  {SNDR_IDEAL:>6.2f} dB")
print(f"  {'No calibration':<44}  {'':>6}  {'':>6}  {SNDR_NO_CAL:>6.2f} dB")
print("=" * 70)

# Which algorithm first hits 80% of the ideal recovery?
target_pct = 0.80
target_sndr = SNDR_NO_CAL + target_pct * (SNDR_IDEAL - SNDR_NO_CAL)
print(f"\n  80% recovery target = {target_sndr:.2f} dB")
for _, key, _ in alg_defs:
    hits = np.where(results[key] >= target_sndr)[0]
    if len(hits):
        print(f"  {DISPLAY[key]:<46}: reached at iteration {hits[0]:3d}")
    else:
        print(f"  {DISPLAY[key]:<46}: did NOT reach target in {N_ITER} iterations")
