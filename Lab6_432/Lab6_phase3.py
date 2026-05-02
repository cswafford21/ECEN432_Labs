"""
ECEN 432 - Lab 6: Phase 3 - Redundancy & Stress Testing
=========================================================
Compares two ADC architectures under all four calibration algorithms.

  Architecture A  2b/stage, no redundancy
    - 3 comparators at -0.50, 0, +0.50 V
    - 4-level sub-DAC at -0.75, -0.25, +0.25, +0.75 V  (step = 0.50 V)
    - Inter-stage gain g = 4
    - Residue range: exactly [-Vref, +Vref] for on-threshold inputs
    - Offset tolerance before clipping: 0 V  (ANY offset clips immediately)

  Architecture B  2.5b/stage, 1-bit redundancy
    - SAME 3 comparators and 4-level DAC as Architecture A
    - Inter-stage gain g = 3  (the ONLY change -- this IS the redundancy)
    - Residue range: [-0.75, +0.75] V  (0.25 V headroom each side)
    - Offset tolerance before clipping: VREF / (2*gain) - bin/2
        = 1/6 - 1/8 = ~0.083 V = 83 mV
    - 30 mV offsets (< 83 mV): ZERO clipping -> near-ideal no-cal SNDR
    - 120 mV offsets (> 83 mV): moderate clipping -> needs calibration

  Why "2.5 bits/stage"?
    The reduced gain means the quantisation step in Vin-space is
    bin_width / gain = 0.5 / 3 = 0.167 V, whereas the stage carries
    4 codes.  Effective bits per stage: log2(4) = 2, but log2(3) extra
    correction bits are "hidden" in the redundancy headroom.  With 4
    stages: 4 x 2 = 8 bits nominal, plus 1 bit of redundancy headroom
    across all stage boundaries -> ~7.5 effective bits after correction.
    In our simulation the correction is handled by the calibration knobs,
    so the ideal SNDR is slightly below the 2b/stage but near-ideal SNDR
    is preserved under much larger offsets.

Three simulation scenarios
--------------------------
  S1  Arch A (g=4),  sigma = 30 mV  (Phase 2 reference)
  S2  Arch B (g=3),  sigma = 30 mV  (redundancy at nominal stress)
  S3  Arch B (g=3),  sigma = 120 mV (4x stress -- worst case)

Outputs
-------
  phase3_S1_2b_30mV.png      scenario S1
  phase3_S2_25b_30mV.png     scenario S2
  phase3_S3_25b_120mV.png    scenario S3
  phase3_summary.png         4-panel summary
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os, time

# ================================================================
#  SHARED CONSTANTS
# ================================================================
VREF      = 1.0
N_STAGES  = 4
N_SAMPLES = 4096
FREQ_BIN  = 97
AMP       = 0.9
N_ITER    = 100

SAVE_DIR = os.path.dirname(os.path.abspath(__file__))

# Threshold and DAC levels (same for both architectures)
THRESHOLDS = np.array([-0.50,  0.00,  0.50])           # 3 comparators
DAC_LEVELS = np.array([-0.75, -0.25,  0.25,  0.75])    # 4 levels
N_COMP     = 3
N_CODES    = 4   # output codes per stage

# Stage gains
GAIN_2B  = 4.0   # Architecture A  -- no redundancy
GAIN_25B = 3.0   # Architecture B  -- 1-bit redundancy (reduced gain)

OFFSET_STD_NOM  = 0.030    # 30 mV nominal stress
OFFSET_STD_HIGH = 0.120    # 120 mV = 4x stress


def gen_sine():
    t = np.arange(N_SAMPLES, dtype=float)
    return AMP * VREF * np.sin(2.0 * np.pi * FREQ_BIN / N_SAMPLES * t)


vin = gen_sine()


# ================================================================
#  PIPELINE ADC MODEL  (generic inter-stage gain)
# ================================================================

def flash_adc(vin_arr, thresholds):
    return np.sum(vin_arr[:, None] > thresholds[None, :], axis=1).astype(np.int32)


def pipeline_adc(vin_arr, comp_offsets, gain_errors, gain,
                 comp_knobs=None, gain_knobs=None):
    """
    4-stage pipeline ADC with selectable inter-stage gain.

    Parameters
    ----------
    gain : float  -- GAIN_2B (4) for Arch A,  GAIN_25B (3) for Arch B
    """
    if comp_knobs is None: comp_knobs = np.zeros_like(comp_offsets)
    if gain_knobs is None: gain_knobs = np.zeros_like(gain_errors)

    buf       = vin_arr.copy()
    all_codes = np.zeros((N_STAGES, len(vin_arr)), dtype=np.int32)

    for s in range(N_STAGES):
        eff_thresh = THRESHOLDS + comp_offsets[s] - comp_knobs[s]
        eff_gain   = gain_errors[s] - gain_knobs[s]
        code       = flash_adc(buf, eff_thresh)
        vdac       = DAC_LEVELS[code]
        residue    = (buf - vdac) * gain * (1.0 + eff_gain)
        all_codes[s] = code
        buf          = np.clip(residue, -VREF, VREF)

    # Radix = int(round(gain)).  With gain=4 (no redundancy) this is base-4
    # reconstruction (same as Phase 1/2).  With gain=3 (1-bit redundancy) the
    # correct radix is 3; using base-4 introduces a large DC offset and kills
    # SNDR.  We also rescale to a fixed [0, 255] float range so compute_sndr
    # (which expects half=128) works identically for both architectures.
    radix       = int(round(gain))
    weights     = np.array([radix**(N_STAGES-1-s) for s in range(N_STAGES)],
                           dtype=np.int64)
    digital_raw = (all_codes.astype(np.int64) * weights[:, None]).sum(axis=0)
    # max possible code = (N_CODES-1) * sum_{s=0}^{N_STAGES-1} radix^s
    max_raw = int((N_CODES - 1) * sum(radix**(N_STAGES-1-s)
                                      for s in range(N_STAGES)))
    # Normalise to [0, 255] (float) so half=128 is always correct
    return digital_raw.astype(float) * 255.0 / max_raw


def compute_sndr(digital_out):
    """SNDR via Hann-windowed FFT (base-4 / 8-bit output)."""
    half   = float(N_CODES**N_STAGES) / 2.0    # = 128
    x      = (digital_out.astype(float) - half) / half
    window = np.hanning(len(x))
    mag    = np.abs(np.fft.rfft(x * window))
    power  = mag**2
    fund   = int(np.argmax(power[1:])) + 1
    lo, hi = max(1, fund - 3), min(len(power) - 1, fund + 3)
    P_sig  = float(np.sum(power[lo : hi + 1]))
    P_nd   = float(np.sum(power[1:])) - P_sig
    return 100.0 if P_nd <= 0.0 else 10.0 * np.log10(P_sig / P_nd)


# ================================================================
#  SCENARIO CONTAINER
# ================================================================

N_KNOB = N_STAGES * N_COMP + N_STAGES    # 16 for both architectures


class Scenario:
    def __init__(self, name, label, gain, offset_std, gain_std, rng_seed=99):
        self.name      = name
        self.label     = label
        self.gain      = gain
        self.off_std   = offset_std
        self.gain_std  = gain_std

        rng            = np.random.RandomState(rng_seed)
        self.offsets   = rng.normal(0.0, offset_std, (N_STAGES, N_COMP))
        self.gains_err = rng.normal(0.0, gain_std,   N_STAGES)

        self.sndr_ideal = compute_sndr(
            pipeline_adc(vin, np.zeros((N_STAGES, N_COMP)), np.zeros(N_STAGES), gain))
        self.sndr_nocal = compute_sndr(
            pipeline_adc(vin, self.offsets, self.gains_err, gain))

    def eval_sndr(self, theta):
        ck = theta[:N_STAGES * N_COMP].reshape(N_STAGES, N_COMP)
        gk = theta[N_STAGES * N_COMP:]
        d  = pipeline_adc(vin, self.offsets, self.gains_err, self.gain, ck, gk)
        return compute_sndr(d)


# ================================================================
#  CALIBRATION ALGORITHMS  (identical to Phase 2, generic)
# ================================================================

def run_lms(sc, n_iter=N_ITER, seed=10):
    """LMS / Normalised SPSA gradient ascent."""
    np.random.seed(seed)
    theta     = np.zeros(N_KNOB)
    sndr_hist = [sc.eval_sndr(theta)]
    c0, step0, gamma = 0.012, 0.010, 0.101

    for k in range(n_iter):
        c_k    = c0 / (k + 1) ** gamma
        step_k = step0 / (k + 1) ** 0.25
        delta  = np.random.choice([-1.0, 1.0], size=N_KNOB)
        sndr_p = sc.eval_sndr(theta + c_k * delta)
        sndr_m = sc.eval_sndr(theta - c_k * delta)
        g_hat  = (sndr_p - sndr_m) / (2.0 * c_k) * delta
        theta  = theta + step_k * (g_hat / (np.linalg.norm(g_hat) + 1e-9))
        sndr_hist.append(sc.eval_sndr(theta))

    return np.array(sndr_hist)


MLP_SCALE = 0.07


class MiniMLP:
    def __init__(self, n_in, n_out, n_hidden=24, seed=0):
        rng     = np.random.RandomState(seed)
        self.W1 = rng.randn(n_hidden, n_in)  * 0.05
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.randn(n_out, n_hidden) * 0.05
        self.b2 = np.zeros(n_out)

    def predict(self, x):
        h = np.tanh(self.W1 @ x + self.b1)
        return np.tanh(self.W2 @ h + self.b2) * MLP_SCALE

    def sgd_step(self, x, target, lr=0.03):
        h   = np.tanh(self.W1 @ x + self.b1)
        raw = self.W2 @ h + self.b2
        out = np.tanh(raw) * MLP_SCALE
        err = out - target
        dr  = err * MLP_SCALE * (1.0 - np.tanh(raw)**2)
        self.W2 -= lr * np.outer(dr, h);  self.b2 -= lr * dr
        dh  = (self.W2.T @ dr) * (1.0 - h**2)
        self.W1 -= lr * np.outer(dh, x);  self.b1 -= lr * dh


def run_pts_ailoops(sc, n_iter=N_ITER, M=8, Ns=4,
                    I_trans=30, gamma_eta=0.3, seed=20):
    """AI-Loops with Parallel Thompson Sampling."""
    np.random.seed(seed)
    N_IN  = 1 + N_KNOB
    nets  = [MiniMLP(N_IN, N_KNOB, seed=seed*100+m) for m in range(M)]
    alpha_ts = np.ones(M);  beta_ts = np.ones(M)
    theta = np.zeros(N_KNOB);  sndr_cur = sc.eval_sndr(theta)
    sndr_hist = [sndr_cur]

    for n in range(n_iter):
        eta = 1.0 if n < I_trans else 1.0 / (gamma_eta * (n - I_trans + 1) + 1.0)
        eta = max(eta, 0.02)
        x_feat = np.concatenate([[-sndr_cur / 50.0], theta / 0.1])
        sel    = np.argsort(np.random.beta(alpha_ts, beta_ts))[-Ns:]
        best_m, best_sndr, best_theta, best_delta = -1, -np.inf, theta.copy(), None

        for m in sel:
            dt  = nets[m].predict(x_feat)
            tc  = np.clip(theta + eta * dt, -0.20, 0.20)
            sc_ = sc.eval_sndr(tc)
            if sc_ > best_sndr:
                best_sndr, best_m, best_theta, best_delta = sc_, m, tc.copy(), dt.copy()

        for m in sel:
            if m == best_m: alpha_ts[m] += 1
            else:           beta_ts[m]  += 1
        for m in sel:
            nets[m].sgd_step(x_feat, best_delta, lr=0.03)

        theta = best_theta;  sndr_cur = best_sndr
        sndr_hist.append(sndr_cur)

    return np.array(sndr_hist)


def run_rl(sc, n_iter=N_ITER, seed=30, N_POP=6):
    """ES with greedy acceptance and decaying learning rate."""
    np.random.seed(seed)
    theta = np.zeros(N_KNOB)
    sigma0, lr = 0.020, 0.028
    sndr_cur  = sc.eval_sndr(theta);  sndr_hist = [sndr_cur]

    for k in range(n_iter):
        sigma_k = max(sigma0 / np.sqrt(1.0 + 0.04 * k), 0.005)
        lr_k    = lr / (1.0 + 0.03 * k)
        half    = N_POP // 2
        eps_raw = [np.random.normal(0, sigma_k, N_KNOB) for _ in range(half)]
        eps_all = eps_raw + [-e for e in eps_raw]
        R       = np.array([sc.eval_sndr(theta + e) for e in eps_all])
        w       = (R - R.mean()) / (R.std() + 1e-8)
        g_es    = sum(w[i] * eps_all[i] for i in range(N_POP)) / (N_POP * sigma_k)
        th_new  = theta + lr_k * g_es
        sn_new  = sc.eval_sndr(th_new)
        if sn_new >= sndr_cur:
            theta = th_new;  sndr_cur = sn_new
        sndr_hist.append(sndr_cur)

    return np.array(sndr_hist)


class CalibAgent:
    def __init__(self, name, indices, c0=0.012, step0=0.010):
        self.name = name;  self.idx = np.array(indices, dtype=int)
        self.c0 = c0;  self.step0 = step0;  self.k = 0

    def step(self, theta_global, eval_fn):
        self.k += 1
        c_k = self.c0 / self.k ** 0.101;  step_k = self.step0 / self.k ** 0.25
        d   = np.random.choice([-1.0, 1.0], size=len(self.idx))
        tp  = theta_global.copy(); tp[self.idx] += c_k * d
        tm  = theta_global.copy(); tm[self.idx] -= c_k * d
        g   = (eval_fn(tp) - eval_fn(tm)) / (2.0 * c_k) * d
        theta_new = theta_global.copy()
        theta_new[self.idx] = theta_global[self.idx] + step_k * g / (np.linalg.norm(g) + 1e-9)
        return theta_new


def run_agentic(sc, n_iter=N_ITER, seed=40):
    """5-agent cooperative calibration with round-robin SPSA."""
    np.random.seed(seed)
    agents = [CalibAgent(f"Stage{s+1}_Comp", list(range(s*N_COMP, (s+1)*N_COMP)))
              for s in range(N_STAGES)] + \
             [CalibAgent("AllGains", list(range(N_STAGES*N_COMP, N_KNOB)))]
    theta = np.zeros(N_KNOB);  sndr_hist = [sc.eval_sndr(theta)]
    for _ in range(n_iter):
        for agent in agents:
            theta = agent.step(theta, sc.eval_sndr)
        sndr_hist.append(sc.eval_sndr(theta))
    return np.array(sndr_hist)


# ================================================================
#  SCENARIO DEFINITIONS
# ================================================================

print("=" * 68)
print("  ECEN 432  Lab 6  --  Phase 3: Redundancy & Stress Testing")
print("=" * 68)
print("  Architecture A : 2b/stage,   gain = 4  (no redundancy)")
print("  Architecture B : 2.5b/stage, gain = 3  (1-bit redundancy)")
print("  Offset clipping tolerance:  Arch A = 0 mV,  Arch B ~= 83 mV")

scenarios = [
    Scenario("S1", "Arch A (g=4), sigma=30mV   no redundancy",
             GAIN_2B,  OFFSET_STD_NOM,  OFFSET_STD_NOM),
    Scenario("S2", "Arch B (g=3), sigma=30mV   1-bit redundancy",
             GAIN_25B, OFFSET_STD_NOM,  OFFSET_STD_NOM),
    Scenario("S3", "Arch B (g=3), sigma=120mV  1-bit redundancy  4x stress",
             GAIN_25B, OFFSET_STD_HIGH, OFFSET_STD_HIGH),
]

for sc in scenarios:
    gap = sc.sndr_ideal - sc.sndr_nocal
    print(f"\n  {sc.name}: {sc.label}")
    print(f"    Ideal SNDR  : {sc.sndr_ideal:.2f} dB")
    print(f"    No-cal SNDR : {sc.sndr_nocal:.2f} dB  (gap = {gap:.2f} dB)")


# ================================================================
#  RUN ALL ALGORITHMS  FOR EACH SCENARIO
# ================================================================

alg_defs = [
    ("LMS / Gradient Descent",      "lms",     run_lms),
    ("AI-Loops + Thompson Sampling","pts",     run_pts_ailoops),
    ("RL (Evolutionary Strategy)",  "rl",      run_rl),
    ("Agentic AI (5 agents)",       "agentic", run_agentic),
]
COLORS  = {"lms":"steelblue","pts":"tomato","rl":"mediumseagreen","agentic":"darkorange"}
DISPLAY = {key: label for label, key, _ in alg_defs}

all_results = {}

for sc in scenarios:
    print(f"\n--- Running {sc.name} ---")
    all_results[sc.name] = {}
    for label, key, fn in alg_defs:
        t0 = time.perf_counter()
        h  = fn(sc)
        t1 = time.perf_counter()
        all_results[sc.name][key] = h
        print(f"  {label:<42}  final={h[-1]:5.2f} dB  "
              f"({h[-1]-sc.sndr_nocal:+.2f} dB)  [{t1-t0:.1f}s]")


# ================================================================
#  PLOTTING
# ================================================================

def plot_scenario(sc, res, ax, prefix=""):
    iters = np.arange(N_ITER + 1)
    for label, key, _ in alg_defs:
        ax.plot(iters, res[key], lw=2.0, color=COLORS[key], label=label)
    ax.axhline(sc.sndr_ideal,  color="black", ls="--", lw=1.5, alpha=0.8,
               label=f"Ideal  ({sc.sndr_ideal:.1f} dB)")
    ax.axhline(sc.sndr_nocal, color="gray",  ls=":",  lw=1.5, alpha=0.8,
               label=f"No-cal ({sc.sndr_nocal:.1f} dB)")
    for _, key, _ in alg_defs:
        v = res[key][-1]
        ax.annotate(f"{v:.1f}", xy=(N_ITER, v), xytext=(N_ITER+1.5, v),
                    fontsize=8, color=COLORS[key], va="center", fontweight="bold")
    ax.set_title(f"{prefix}{sc.label}", fontsize=10, fontweight="bold")
    ax.set_xlabel("Calibration Iteration");  ax.set_ylabel("SNDR  (dB)")
    ax.set_xlim(-1, N_ITER + 14);  ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.25)


# ── Individual scenario plots ─────────────────────────────────────
fnames = ["phase3_S1_2b_30mV.png", "phase3_S2_25b_30mV.png", "phase3_S3_25b_120mV.png"]
for sc, fname in zip(scenarios, fnames):
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_scenario(sc, all_results[sc.name], ax, prefix=f"{sc.name}: ")
    fig.suptitle("ECEN 432 Lab 6 -- Phase 3: Calibration Comparison",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(SAVE_DIR, fname)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved -> {path}")


# ── 4-panel summary ────────────────────────────────────────────────
fig = plt.figure(figsize=(17, 13))
fig.suptitle(
    "ECEN 432 Lab 6 -- Phase 3 Summary\n"
    "2b/stage (gain=4, no redundancy)  vs  2.5b/stage (gain=3, 1-bit redundancy)",
    fontsize=12, fontweight="bold", y=0.995,
)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.52, wspace=0.33)

for col, sc in enumerate(scenarios):
    ax = fig.add_subplot(gs[0, col])
    plot_scenario(sc, all_results[sc.name], ax,
                  prefix=f"({chr(65+col)}) ")

# Bar chart: ideal / no-cal / best-calibrated
ax_bar = fig.add_subplot(gs[1, 0:2])
sc_lbls    = [sc.name for sc in scenarios]
ideal_v    = [sc.sndr_ideal  for sc in scenarios]
nocal_v    = [sc.sndr_nocal  for sc in scenarios]
best_v     = [max(all_results[sc.name][k][-1] for k in COLORS) for sc in scenarios]

x, w = np.arange(len(scenarios)), 0.25
for vals, offset, label, color in [
        (ideal_v, -w, "Ideal",         "steelblue"),
        (nocal_v,  0, "No-cal",        "gray"),
        (best_v,  +w, "Best cal @100", "mediumseagreen")]:
    bars = ax_bar.bar(x + offset, vals, w, label=label, color=color, alpha=0.85)
    for bar in bars:
        h = bar.get_height()
        ax_bar.text(bar.get_x() + bar.get_width()/2, h + 0.2,
                    f"{h:.1f}", ha="center", va="bottom", fontsize=8.5)

ax_bar.set_xticks(x)
ax_bar.set_xticklabels([f"{sc.name}\n{sc.label[:28]}" for sc in scenarios], fontsize=8)
ax_bar.set_ylabel("SNDR (dB)");  ax_bar.legend(fontsize=9);  ax_bar.grid(True, alpha=0.25, axis="y")
ax_bar.set_title("(D) Ideal / No-cal / Best-calibrated SNDR by Scenario",
                 fontsize=10, fontweight="bold")

# Convergence table
ax_t = fig.add_subplot(gs[1, 2]);  ax_t.axis("off")
cell_data = []
for _, key, _ in alg_defs:
    row = []
    for sc in scenarios:
        tgt  = sc.sndr_nocal + 0.80 * (sc.sndr_ideal - sc.sndr_nocal)
        hits = np.where(all_results[sc.name][key] >= tgt)[0]
        row.append(str(hits[0]) if len(hits) else ">100")
    cell_data.append(row)

tbl = ax_t.table(cellText=cell_data,
                  rowLabels=[DISPLAY[k][:22] for _, k, _ in alg_defs],
                  colLabels=[sc.name for sc in scenarios],
                  loc="center", cellLoc="center")
tbl.auto_set_font_size(False);  tbl.set_fontsize(9);  tbl.scale(1.2, 1.7)
ax_t.set_title("(E) Iteration to 80%\nrecovery target",
               fontsize=10, fontweight="bold", pad=70)

summary_path = os.path.join(SAVE_DIR, "phase3_summary.png")
plt.savefig(summary_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"\nSummary saved -> {summary_path}")


# ================================================================
#  PRINTED RESULTS
# ================================================================
print("\n" + "=" * 70)
print(f"  Phase 3 Summary  --  Final SNDR at iteration {N_ITER}")
print("=" * 70)
print(f"  {'Algorithm':<40}" + "".join(f"  {sc.name:>8}" for sc in scenarios))
print("-" * 70)
for _, key, _ in alg_defs:
    row = f"  {DISPLAY[key]:<40}"
    for sc in scenarios:
        row += f"  {all_results[sc.name][key][-1]:>7.2f}"
    print(row + " dB")
print("-" * 70)
print(f"  {'Ideal':40}" +
      "".join(f"  {sc.sndr_ideal:>7.2f}" for sc in scenarios) + " dB")
print(f"  {'No calibration':40}" +
      "".join(f"  {sc.sndr_nocal:>7.2f}" for sc in scenarios) + " dB")
print("=" * 70)

print("\n  Iteration to reach 80% recovery ('n/a' = not reached):")
for _, key, _ in alg_defs:
    line = f"  {DISPLAY[key]:<40}"
    for sc in scenarios:
        tgt  = sc.sndr_nocal + 0.80 * (sc.sndr_ideal - sc.sndr_nocal)
        hits = np.where(all_results[sc.name][key] >= tgt)[0]
        line += f"  {'iter'+str(hits[0]):>8}" if len(hits) else f"  {'n/a':>8}"
    print(line)

print("\n  Key conclusion:")
print(f"  S1 no-cal gap  = {scenarios[0].sndr_ideal - scenarios[0].sndr_nocal:.2f} dB "
      f" (30 mV offsets CLIP in 2b/stage,   gain=4)")
print(f"  S2 no-cal gap  = {scenarios[1].sndr_ideal - scenarios[1].sndr_nocal:.2f} dB "
      f" (30 mV offsets do NOT clip in 2.5b, gain=3 -- tolerance = 83 mV)")
print(f"  S3 no-cal gap  = {scenarios[2].sndr_ideal - scenarios[2].sndr_nocal:.2f} dB "
      f" (120 mV offsets exceed 83 mV, clipping occurs -- needs calibration)")
