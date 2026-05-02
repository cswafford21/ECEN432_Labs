"""
ECEN 432  Lab 6 - Phase 4 (Bonus)
==================================
3rd-order residue-amplifier nonlinearity  +  background cancellation.

Model
-----
Each of the 4 pipeline stages has a residue amplifier with a fixed
3rd-order nonlinearity coefficient  nl3_s  (drawn once per run):

    v_residue = (vin - vdac) * G * (1 + gain_err_s)
              + nl3_s  * (vin - vdac)^3      <- physical nonlinearity
              - nl3k_s * (vin - vdac)^3      <- digital correction knob

When nl3k_s = nl3_s  the nonlinearity is perfectly cancelled.

Architecture used:  Phase-1/2 baseline  (Arch A: gain = 4, no redundancy)
Non-idealities   :  same fixed seed-99 offsets + gain errors as Phase 2
                    + seed-42 nl3 coefficients  (sigma = NL3_STD V^-2)

Calibration modes
-----------------
  Linear (16 knobs)  --  optimise comparator + gain knobs only.
                          nl3 distortion remains; partial SNDR recovery.
  Full   (20 knobs)  --  linear knobs + 4 nl3 correction knobs.
                          Background canceller learns nl3 coefficients.
  Background staged  --  linear calibration for N_ITER iterations,
                          then nl3 correction activated for N_ITER more.
                          Emulates a real background-calibration sequence.

Algorithms
----------
  LMS  (normalised SPSA)
  RL   (Evolutionary Strategy, greedy acceptance)
  Agentic AI  (5 or 6 cooperative SPSA agents)

Outputs
-------
  phase4_spectra.png       FFT spectra before / after each calibration stage
  phase4_convergence.png   SNDR vs iterations  (linear vs full, all 3 algs)
  phase4_background.png    Two-stage background calibration demo (LMS)
  phase4_summary.png       4-panel bar + table summary
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os, time

# ================================================================
#  CONSTANTS  (identical to Phase 1 / 2 baseline)
# ================================================================
VREF      = 1.0
N_STAGES  = 4
N_SAMPLES = 4096
FREQ_BIN  = 97          # prime bin -> coherent sampling, no leakage
AMP       = 0.9
N_ITER    = 100
GAIN      = 4.0

THRESHOLDS = np.array([-0.50,  0.00,  0.50])
DAC_LEVELS = np.array([-0.75, -0.25,  0.25,  0.75])
N_COMP     = 3
N_CODES    = 4

SAVE_DIR = os.path.dirname(os.path.abspath(__file__))

N_KNOB_LIN = N_STAGES * N_COMP + N_STAGES   # 16  (comp + gain)
N_KNOB_NL  = N_STAGES                        # 4   (one nl3 knob per stage)
N_KNOB_P4  = N_KNOB_LIN + N_KNOB_NL         # 20  (full Phase-4 vector)

# Nonlinearity strength: sigma of nl3 coefficient  [V^-2]
# The nonlinearity uses buf**3 (full stage-input amplitude, up to ±VREF) so
# the cubic error at peak input (~0.9V) is nl3 * 0.729V -- large enough to
# shift flash-ADC threshold crossings in subsequent stages and produce
# visible HD3 distortion.
# NL3_STD = 0.5  ->  SNDR_nl_only ~ 38 dB  (~8 dB below ideal).
NL3_STD = 0.5

vin = AMP * VREF * np.sin(2.0 * np.pi * FREQ_BIN / N_SAMPLES * np.arange(N_SAMPLES))

# ================================================================
#  FIXED NON-IDEAL PARAMETERS
# ================================================================
_rp = np.random.RandomState(99)
FIXED_OFFSETS = _rp.normal(0.0, 0.030, (N_STAGES, N_COMP))
FIXED_GAINS   = _rp.normal(0.0, 0.030,  N_STAGES)

_rn = np.random.RandomState(42)
FIXED_NL3     = _rn.normal(0.0, NL3_STD, N_STAGES)


# ================================================================
#  PIPELINE ADC MODEL  (with 3rd-order nonlinearity + correction)
# ================================================================

def flash_adc(vin_arr, thresholds):
    return np.sum(vin_arr[:, None] > thresholds[None, :], axis=1).astype(np.int32)


def pipeline_adc_nl(vin_arr, comp_offsets, gain_errors, nl3_coeffs,
                    comp_knobs, gain_knobs, nl3_knobs):
    """
    4-stage pipeline ADC with 3rd-order residue-amplifier nonlinearity.

    Parameters
    ----------
    nl3_coeffs : (N_STAGES,) array  -- fixed physical nl3 per stage
    nl3_knobs  : (N_STAGES,) array  -- digital correction (optimised)

    Net 3rd-order contribution at stage s:
        (nl3_coeffs[s] - nl3_knobs[s]) * v_err^3
    Perfect cancellation when nl3_knobs == nl3_coeffs.
    """
    if comp_knobs is None: comp_knobs = np.zeros_like(comp_offsets)
    if gain_knobs is None: gain_knobs = np.zeros_like(gain_errors)
    if nl3_knobs  is None: nl3_knobs  = np.zeros_like(nl3_coeffs)

    buf       = vin_arr.copy()
    all_codes = np.zeros((N_STAGES, len(vin_arr)), dtype=np.int32)

    for s in range(N_STAGES):
        eff_thresh = THRESHOLDS + comp_offsets[s] - comp_knobs[s]
        eff_gain   = gain_errors[s] - gain_knobs[s]

        code  = flash_adc(buf, eff_thresh)
        vdac  = DAC_LEVELS[code]
        v_err = buf - vdac                          # pre-amplifier error signal

        residue = v_err * GAIN * (1.0 + eff_gain) \
                + (nl3_coeffs[s] - nl3_knobs[s]) * buf**3    # nl3 uses full stage input

        all_codes[s] = code
        buf = np.clip(residue, -VREF, VREF)

    # Base-4 reconstruction (gain = 4 exactly)
    weights  = np.array([N_CODES**(N_STAGES-1-s) for s in range(N_STAGES)], dtype=np.int64)
    max_raw  = int((N_CODES-1) * sum(N_CODES**(N_STAGES-1-s) for s in range(N_STAGES)))  # 255
    dig_raw  = (all_codes.astype(np.int64) * weights[:, None]).sum(axis=0)
    return dig_raw.astype(float) * 255.0 / max_raw   # normalised to [0, 255]


def compute_sndr(digital_out):
    """SNDR via Hann-windowed FFT (works for [0,255] float output)."""
    half   = 128.0
    x      = (digital_out - half) / half
    window = np.hanning(len(x))
    mag    = np.abs(np.fft.rfft(x * window))
    power  = mag**2
    fund   = int(np.argmax(power[1:])) + 1
    lo, hi = max(1, fund - 3), min(len(power) - 1, fund + 3)
    P_sig  = float(np.sum(power[lo : hi + 1]))
    P_nd   = float(np.sum(power[1:])) - P_sig
    return 100.0 if P_nd <= 0.0 else 10.0 * np.log10(P_sig / P_nd)


def compute_spectrum_db(digital_out):
    """Return one-sided magnitude spectrum in dBFS (re: fundamental bin)."""
    half   = 128.0
    x      = (digital_out - half) / half
    window = np.hanning(len(x))
    mag    = np.abs(np.fft.rfft(x * window))
    ref    = mag[FREQ_BIN]
    return 20.0 * np.log10(mag / (ref + 1e-30) + 1e-30)


# ================================================================
#  EVAL WRAPPERS  (for linear-only and full calibration)
# ================================================================

def _ck_gk(theta16):
    return (theta16[:N_STAGES*N_COMP].reshape(N_STAGES, N_COMP),
            theta16[N_STAGES*N_COMP:])


def eval_linear(theta16):
    """SNDR with 16 linear knobs only; nl3 uncorrected."""
    ck, gk = _ck_gk(theta16)
    return compute_sndr(
        pipeline_adc_nl(vin, FIXED_OFFSETS, FIXED_GAINS, FIXED_NL3,
                        ck, gk, np.zeros(N_STAGES)))


def eval_full(theta20):
    """SNDR with 20 knobs (linear + nl3 correction)."""
    ck = theta20[:N_STAGES*N_COMP].reshape(N_STAGES, N_COMP)
    gk = theta20[N_STAGES*N_COMP : N_KNOB_LIN]
    nk = theta20[N_KNOB_LIN:]
    return compute_sndr(
        pipeline_adc_nl(vin, FIXED_OFFSETS, FIXED_GAINS, FIXED_NL3,
                        ck, gk, nk))


# ================================================================
#  REFERENCE SNDRs
# ================================================================
_z4  = np.zeros((N_STAGES, N_COMP))
_z1  = np.zeros(N_STAGES)

sndr_ideal   = compute_sndr(pipeline_adc_nl(vin, _z4, _z1, _z1, _z4, _z1, _z1))
sndr_nl_only = compute_sndr(pipeline_adc_nl(vin, _z4, _z1, FIXED_NL3, _z4, _z1, _z1))
sndr_nocal   = compute_sndr(pipeline_adc_nl(vin, FIXED_OFFSETS, FIXED_GAINS, FIXED_NL3,
                                             _z4, _z1, _z1))

print("=" * 70)
print("  ECEN 432  Lab 6 -- Phase 4: Nonlinearity & Background Cancellation")
print("=" * 70)
print(f"  NL3 coefficients (V^-2) : {np.round(FIXED_NL3, 4)}")
print(f"  Ideal SNDR               : {sndr_ideal:.2f} dB  (no errors at all)")
print(f"  NL3-only SNDR            : {sndr_nl_only:.2f} dB  (nl3 alone, no offset/gain)")
print(f"  No-cal SNDR              : {sndr_nocal:.2f} dB  (offset + gain + nl3)")
print(f"  Expected HD3 bin         : {3*FREQ_BIN}  (= 3 x {FREQ_BIN})")


# ================================================================
#  CALIBRATION ALGORITHMS  (generic: accept eval_fn + n_knob)
# ================================================================

# ── LMS / Normalised SPSA ────────────────────────────────────────

def run_lms(eval_fn, n_knob, n_iter=N_ITER, seed=10):
    np.random.seed(seed)
    theta     = np.zeros(n_knob)
    sndr_hist = [eval_fn(theta)]
    c0, step0, gamma = 0.012, 0.010, 0.101

    for k in range(n_iter):
        c_k    = c0 / (k + 1)**gamma
        step_k = step0 / (k + 1)**0.25
        delta  = np.random.choice([-1.0, 1.0], size=n_knob)
        sndr_p = eval_fn(theta + c_k * delta)
        sndr_m = eval_fn(theta - c_k * delta)
        g_hat  = (sndr_p - sndr_m) / (2.0 * c_k) * delta
        theta  = theta + step_k * (g_hat / (np.linalg.norm(g_hat) + 1e-9))
        sndr_hist.append(eval_fn(theta))

    return np.array(sndr_hist), theta


# ── RL  (ES with greedy acceptance) ─────────────────────────────

def run_rl(eval_fn, n_knob, n_iter=N_ITER, seed=30, N_POP=6):
    np.random.seed(seed)
    theta     = np.zeros(n_knob)
    sigma0, lr = 0.020, 0.028
    sndr_cur   = eval_fn(theta)
    sndr_hist  = [sndr_cur]

    for k in range(n_iter):
        sigma_k = max(sigma0 / np.sqrt(1.0 + 0.04 * k), 0.005)
        lr_k    = lr / (1.0 + 0.03 * k)
        half    = N_POP // 2
        eps_raw = [np.random.normal(0, sigma_k, n_knob) for _ in range(half)]
        eps_all = eps_raw + [-e for e in eps_raw]
        R       = np.array([eval_fn(theta + e) for e in eps_all])
        w       = (R - R.mean()) / (R.std() + 1e-8)
        g_es    = sum(w[i] * eps_all[i] for i in range(N_POP)) / (N_POP * sigma_k)
        th_new  = theta + lr_k * g_es
        sn_new  = eval_fn(th_new)
        if sn_new >= sndr_cur:
            theta = th_new; sndr_cur = sn_new
        sndr_hist.append(sndr_cur)

    return np.array(sndr_hist), theta


# ── Agentic AI  (cooperative SPSA subspace agents) ───────────────

class CalibAgent:
    def __init__(self, name, indices, c0=0.012, step0=0.010):
        self.name = name
        self.idx  = np.array(indices, dtype=int)
        self.c0   = c0;  self.step0 = step0;  self.k = 0

    def step(self, theta_global, eval_fn):
        self.k += 1
        c_k    = self.c0   / self.k**0.101
        step_k = self.step0 / self.k**0.25
        d      = np.random.choice([-1.0, 1.0], size=len(self.idx))
        tp = theta_global.copy(); tp[self.idx] += c_k * d
        tm = theta_global.copy(); tm[self.idx] -= c_k * d
        g  = (eval_fn(tp) - eval_fn(tm)) / (2.0 * c_k) * d
        th_new = theta_global.copy()
        th_new[self.idx] = theta_global[self.idx] + step_k * g / (np.linalg.norm(g) + 1e-9)
        return th_new


def make_agents(n_knob):
    """Build agent list based on knob count (16 = linear, 20 = full)."""
    agents = [CalibAgent(f"Stage{s+1}_Comp", list(range(s*N_COMP, (s+1)*N_COMP)))
              for s in range(N_STAGES)]
    agents.append(CalibAgent("AllGains", list(range(N_STAGES*N_COMP, N_KNOB_LIN))))
    if n_knob > N_KNOB_LIN:
        agents.append(CalibAgent("NL3_Corr", list(range(N_KNOB_LIN, n_knob))))
    return agents


def run_agentic(eval_fn, n_knob, n_iter=N_ITER, seed=40):
    np.random.seed(seed)
    agents    = make_agents(n_knob)
    theta     = np.zeros(n_knob)
    sndr_hist = [eval_fn(theta)]

    for _ in range(n_iter):
        for agent in agents:
            theta = agent.step(theta, eval_fn)
        sndr_hist.append(eval_fn(theta))

    return np.array(sndr_hist), theta


# ================================================================
#  RUN ALL ALGORITHMS  x  BOTH MODES
# ================================================================

print("\n--- Running Linear Calibration (16 knobs: offset + gain only) ---")
results_lin = {}
for name, fn in [("LMS", run_lms), ("RL", run_rl), ("Agentic", run_agentic)]:
    t0 = time.perf_counter()
    h, th = fn(eval_linear, N_KNOB_LIN)
    t1 = time.perf_counter()
    results_lin[name] = (h, th)
    print(f"  {name:<10}  final={h[-1]:.2f} dB  "
          f"(+{h[-1]-sndr_nocal:.2f} dB vs no-cal)  [{t1-t0:.1f}s]")

print("\n--- Running Full Calibration (20 knobs: + nl3 correction) ---")
results_full = {}
for name, fn in [("LMS", run_lms), ("RL", run_rl), ("Agentic", run_agentic)]:
    t0 = time.perf_counter()
    h, th = fn(eval_full, N_KNOB_P4)
    t1 = time.perf_counter()
    results_full[name] = (h, th)
    print(f"  {name:<10}  final={h[-1]:.2f} dB  "
          f"(+{h[-1]-sndr_nocal:.2f} dB vs no-cal)  [{t1-t0:.1f}s]")


# ================================================================
#  TWO-STAGE BACKGROUND CALIBRATION DEMO  (LMS)
#  Stage 1: linear knobs for N_ITER iterations
#  Stage 2: nl3 correction ON for N_ITER more iterations
# ================================================================

print("\n--- Two-stage Background Calibration Demo (LMS) ---")

def run_background_staged(n_iter_each=N_ITER, seed=10):
    """
    Stage 1  (iter 0 .. n_iter_each):
        Optimise linear knobs (16), nl3_knobs = 0.
    Stage 2  (iter n_iter_each .. 2*n_iter_each):
        Keep running from Stage 1 solution;
        now optimise ALL 20 knobs (nl3 calibration activates).
    """
    np.random.seed(seed)
    # -- Stage 1: linear calibration --
    theta16  = np.zeros(N_KNOB_LIN)
    hist_s1  = [eval_linear(theta16)]
    c0, step0, gamma = 0.012, 0.010, 0.101

    for k in range(n_iter_each):
        c_k    = c0 / (k + 1)**gamma
        step_k = step0 / (k + 1)**0.25
        delta  = np.random.choice([-1.0, 1.0], size=N_KNOB_LIN)
        sp = eval_linear(theta16 + c_k * delta)
        sm = eval_linear(theta16 - c_k * delta)
        g  = (sp - sm) / (2.0 * c_k) * delta
        theta16 += step_k * (g / (np.linalg.norm(g) + 1e-9))
        hist_s1.append(eval_linear(theta16))

    # -- Stage 2: extend to 20 knobs, nl3 correction activates --
    theta20 = np.concatenate([theta16, np.zeros(N_KNOB_NL)])
    hist_s2 = [eval_full(theta20)]

    for k in range(n_iter_each):
        c_k    = c0 / (k + 1)**gamma
        step_k = step0 / (k + 1)**0.25
        delta  = np.random.choice([-1.0, 1.0], size=N_KNOB_P4)
        sp = eval_full(theta20 + c_k * delta)
        sm = eval_full(theta20 - c_k * delta)
        g  = (sp - sm) / (2.0 * c_k) * delta
        theta20 += step_k * (g / (np.linalg.norm(g) + 1e-9))
        hist_s2.append(eval_full(theta20))

    return np.array(hist_s1), np.array(hist_s2), theta20

bg_hist_s1, bg_hist_s2, bg_theta_final = run_background_staged()
print(f"  Stage 1 (linear)  end SNDR : {bg_hist_s1[-1]:.2f} dB")
print(f"  Stage 2 (nl3 ON)  end SNDR : {bg_hist_s2[-1]:.2f} dB")

# nl3 estimates recovered from final theta
nl3_estimated = bg_theta_final[N_KNOB_LIN:]
nl3_error     = nl3_estimated - FIXED_NL3
print(f"  True NL3 coeff   : {np.round(FIXED_NL3, 4)}")
print(f"  Estimated NL3    : {np.round(nl3_estimated, 4)}")
print(f"  Estimation error : {np.round(nl3_error, 4)}")


# ================================================================
#  SPECTRUM COMPARISON  (one-sided FFT in dBFS)
# ================================================================

# Best calibration thetas
best_lin_theta  = max(results_lin.values(),  key=lambda x: x[0][-1])[1]
best_full_theta = max(results_full.values(), key=lambda x: x[0][-1])[1]

spec_ideal   = compute_spectrum_db(pipeline_adc_nl(vin, _z4,  _z1,  _z1,        _z4, _z1, _z1))
spec_nocal   = compute_spectrum_db(pipeline_adc_nl(vin, FIXED_OFFSETS, FIXED_GAINS, FIXED_NL3,
                                                    _z4, _z1, _z1))
ck_l, gk_l   = _ck_gk(best_lin_theta)
spec_lincal  = compute_spectrum_db(pipeline_adc_nl(vin, FIXED_OFFSETS, FIXED_GAINS, FIXED_NL3,
                                                    ck_l, gk_l, _z1))
ck_f  = best_full_theta[:N_STAGES*N_COMP].reshape(N_STAGES, N_COMP)
gk_f  = best_full_theta[N_STAGES*N_COMP:N_KNOB_LIN]
nk_f  = best_full_theta[N_KNOB_LIN:]
spec_fullcal = compute_spectrum_db(pipeline_adc_nl(vin, FIXED_OFFSETS, FIXED_GAINS, FIXED_NL3,
                                                    ck_f, gk_f, nk_f))
freqs = np.arange(len(spec_ideal))   # bin indices (x-axis)


# ================================================================
#  PLOT 1: FFT SPECTRA
# ================================================================

fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey=True)
fig.suptitle("ECEN 432 Lab 6 -- Phase 4: FFT Spectra  (dBFS relative to fundamental)",
             fontsize=12, fontweight="bold")

specs   = [spec_ideal, spec_nocal, spec_lincal, spec_fullcal]
titles  = [f"Ideal  (SNDR={sndr_ideal:.1f} dB)",
           f"No calibration  (SNDR={sndr_nocal:.1f} dB)",
           f"Linear cal  (SNDR={compute_sndr(pipeline_adc_nl(vin,FIXED_OFFSETS,FIXED_GAINS,FIXED_NL3,ck_l,gk_l,_z1)):.1f} dB)",
           f"Full cal + NL3  (SNDR={compute_sndr(pipeline_adc_nl(vin,FIXED_OFFSETS,FIXED_GAINS,FIXED_NL3,ck_f,gk_f,nk_f)):.1f} dB)"]
colors  = ["steelblue", "tomato", "orange", "mediumseagreen"]

for ax, sp, title, col in zip(axes.flat, specs, titles, colors):
    ax.plot(freqs[:N_SAMPLES//2], sp[:N_SAMPLES//2], lw=0.8, color=col)
    ax.axvline(FREQ_BIN,       color="black",  lw=1.5, ls="--", alpha=0.7, label=f"f_in  (bin {FREQ_BIN})")
    ax.axvline(3 * FREQ_BIN,   color="purple", lw=1.5, ls=":",  alpha=0.8, label=f"HD3  (bin {3*FREQ_BIN})")
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("FFT bin"); ax.set_ylabel("Magnitude (dBFS)")
    ax.set_xlim(0, 600);  ax.set_ylim(-90, 5)
    ax.legend(fontsize=8, loc="upper right"); ax.grid(True, alpha=0.25)

plt.tight_layout()
p1 = os.path.join(SAVE_DIR, "phase4_spectra.png")
plt.savefig(p1, dpi=150, bbox_inches="tight"); plt.show()
print(f"\nSaved -> {p1}")


# ================================================================
#  PLOT 2: CONVERGENCE  (linear vs full, 3 algorithms)
# ================================================================

COLORS = {"LMS": "steelblue", "RL": "mediumseagreen", "Agentic": "darkorange"}
iters  = np.arange(N_ITER + 1)

fig, axes = plt.subplots(1, 3, figsize=(16, 6), sharey=True)
fig.suptitle("ECEN 432 Lab 6 -- Phase 4: SNDR Convergence\n"
             "Solid = Full calibration (20 knobs)   |   Dashed = Linear calibration (16 knobs)",
             fontsize=11, fontweight="bold")

for ax, name in zip(axes, ["LMS", "RL", "Agentic"]):
    h_lin  = results_lin[name][0]
    h_full = results_full[name][0]
    ax.plot(iters, h_lin,  lw=2.0, ls="--", color=COLORS[name], alpha=0.6,
            label=f"Linear cal  ({h_lin[-1]:.1f} dB)")
    ax.plot(iters, h_full, lw=2.5, ls="-",  color=COLORS[name],
            label=f"Full cal    ({h_full[-1]:.1f} dB)")
    ax.axhline(sndr_ideal,  ls="--", lw=1.2, color="black",  alpha=0.8,
               label=f"Ideal  ({sndr_ideal:.1f} dB)")
    ax.axhline(sndr_nl_only, ls=":",  lw=1.2, color="gray",   alpha=0.8,
               label=f"NL3-only  ({sndr_nl_only:.1f} dB)")
    ax.axhline(sndr_nocal,  ls=":",  lw=1.2, color="red",    alpha=0.7,
               label=f"No cal  ({sndr_nocal:.1f} dB)")
    ax.set_title(name, fontsize=12, fontweight="bold", color=COLORS[name])
    ax.set_xlabel("Calibration iteration"); ax.set_ylabel("SNDR (dB)")
    ax.legend(fontsize=8, loc="lower right"); ax.grid(True, alpha=0.25)
    ax.set_xlim(-1, N_ITER + 5)

plt.tight_layout()
p2 = os.path.join(SAVE_DIR, "phase4_convergence.png")
plt.savefig(p2, dpi=150, bbox_inches="tight"); plt.show()
print(f"Saved -> {p2}")


# ================================================================
#  PLOT 3: TWO-STAGE BACKGROUND CALIBRATION
# ================================================================

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("ECEN 432 Lab 6 -- Phase 4: Two-Stage Background Calibration  (LMS)",
             fontsize=12, fontweight="bold")

iters1 = np.arange(N_ITER + 1)
iters2 = np.arange(N_ITER + 1)

ax1.plot(iters1, bg_hist_s1, lw=2.5, color="steelblue", label="Stage 1: linear knobs")
ax1.axhline(sndr_ideal,   ls="--", lw=1.5, color="black", alpha=0.8, label=f"Ideal  ({sndr_ideal:.1f} dB)")
ax1.axhline(sndr_nl_only, ls=":",  lw=1.5, color="gray",  alpha=0.8, label=f"NL3-only  ({sndr_nl_only:.1f} dB)")
ax1.axhline(sndr_nocal,   ls=":",  lw=1.5, color="red",   alpha=0.7, label=f"No-cal  ({sndr_nocal:.1f} dB)")
ax1.set_title("(A)  Stage 1: Linear Calibration\n(offset + gain knobs, nl3 still active)",
              fontsize=10, fontweight="bold")
ax1.set_xlabel("Iteration"); ax1.set_ylabel("SNDR (dB)")
ax1.legend(fontsize=9); ax1.grid(True, alpha=0.25)

ax2.plot(iters2, bg_hist_s2, lw=2.5, color="darkorange",
         label=f"Stage 2: nl3 correction ON  ({bg_hist_s2[-1]:.1f} dB)")
ax2.axhline(sndr_ideal,     ls="--", lw=1.5, color="black", alpha=0.8, label=f"Ideal  ({sndr_ideal:.1f} dB)")
ax2.axhline(bg_hist_s1[-1], ls=":",  lw=1.5, color="steelblue", alpha=0.9,
            label=f"Stage-1 plateau  ({bg_hist_s1[-1]:.1f} dB)")
ax2.set_title("(B)  Stage 2: NL3 Background Cancellation\n(starts from Stage-1 solution)",
              fontsize=10, fontweight="bold")
ax2.set_xlabel("Additional NL3-calibration iterations"); ax2.set_ylabel("SNDR (dB)")
ax2.legend(fontsize=9); ax2.grid(True, alpha=0.25)

plt.tight_layout()
p3 = os.path.join(SAVE_DIR, "phase4_background.png")
plt.savefig(p3, dpi=150, bbox_inches="tight"); plt.show()
print(f"Saved -> {p3}")


# ================================================================
#  PLOT 4: SUMMARY  (4-panel)
# ================================================================

fig = plt.figure(figsize=(17, 12))
fig.suptitle("ECEN 432 Lab 6 -- Phase 4 Summary\n"
             "3rd-Order Nonlinearity + Background Cancellation",
             fontsize=12, fontweight="bold", y=0.997)
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.48, wspace=0.32)

# ── Panel A: bar chart ────────────────────────────────────────────
ax_bar = fig.add_subplot(gs[0, 0])
alg_names  = list(COLORS.keys())
bar_vals   = {
    "No-cal":   [sndr_nocal] * 3,
    "Lin cal":  [results_lin[n][0][-1]  for n in alg_names],
    "Full cal": [results_full[n][0][-1] for n in alg_names],
}
x = np.arange(len(alg_names)); w = 0.22
for i, (lbl, vals, col) in enumerate(zip(bar_vals.keys(), bar_vals.values(),
                                         ["gray", "steelblue", "mediumseagreen"])):
    bars = ax_bar.bar(x + (i - 1)*w, vals, w, label=lbl, color=col, alpha=0.85)
    for bar in bars:
        h = bar.get_height()
        ax_bar.text(bar.get_x() + bar.get_width()/2, h + 0.2,
                    f"{h:.1f}", ha="center", va="bottom", fontsize=7)

ax_bar.axhline(sndr_ideal, ls="--", lw=1.5, color="black", alpha=0.8, label=f"Ideal ({sndr_ideal:.1f})")
ax_bar.set_xticks(x); ax_bar.set_xticklabels(alg_names, fontsize=10)
ax_bar.set_ylabel("SNDR (dB)"); ax_bar.legend(fontsize=8)
ax_bar.set_title("(A) SNDR by Algorithm & Calibration Mode", fontsize=10, fontweight="bold")
ax_bar.grid(True, alpha=0.25, axis="y")

# ── Panel B: NL3 convergence (Agentic, linear vs full) ───────────
ax_b = fig.add_subplot(gs[0, 1])
ax_b.plot(iters, results_lin["Agentic"][0],  lw=2, ls="--", color="darkorange",
          alpha=0.7, label=f"Agentic linear  ({results_lin['Agentic'][0][-1]:.1f} dB)")
ax_b.plot(iters, results_full["Agentic"][0], lw=2.5, color="darkorange",
          label=f"Agentic full    ({results_full['Agentic'][0][-1]:.1f} dB)")
ax_b.plot(iters, results_lin["RL"][0],       lw=2, ls="--", color="mediumseagreen",
          alpha=0.7, label=f"RL linear  ({results_lin['RL'][0][-1]:.1f} dB)")
ax_b.plot(iters, results_full["RL"][0],      lw=2.5, color="mediumseagreen",
          label=f"RL full    ({results_full['RL'][0][-1]:.1f} dB)")
ax_b.axhline(sndr_ideal,  ls="--", lw=1.2, color="black",  alpha=0.8)
ax_b.axhline(sndr_nocal,  ls=":",  lw=1.2, color="red",    alpha=0.6)
ax_b.set_title("(B) Best Algorithms: Linear vs Full Calibration", fontsize=10, fontweight="bold")
ax_b.set_xlabel("Iteration"); ax_b.set_ylabel("SNDR (dB)")
ax_b.legend(fontsize=7); ax_b.grid(True, alpha=0.25)

# ── Panel C: background-staged (LMS) ─────────────────────────────
ax_c = fig.add_subplot(gs[1, 0])
full_bg = np.concatenate([bg_hist_s1, bg_hist_s2[1:]])
x_full  = np.arange(len(full_bg))
ax_c.plot(x_full[:N_ITER+1], full_bg[:N_ITER+1], lw=2.5, color="steelblue",
          label="Stage 1: linear (offset+gain)")
ax_c.plot(x_full[N_ITER:],   full_bg[N_ITER:],   lw=2.5, color="darkorange",
          label="Stage 2: nl3 canceller ON")
ax_c.axvline(N_ITER, ls="--", lw=1.5, color="purple", alpha=0.8, label="NL3 calibration activates")
ax_c.axhline(sndr_ideal,  ls="--", lw=1.2, color="black",  alpha=0.8, label=f"Ideal ({sndr_ideal:.1f} dB)")
ax_c.axhline(sndr_nocal,  ls=":",  lw=1.2, color="red",    alpha=0.6, label=f"No-cal ({sndr_nocal:.1f} dB)")
ax_c.set_title("(C) Two-Stage Background Calibration (LMS)", fontsize=10, fontweight="bold")
ax_c.set_xlabel("Total calibration iteration"); ax_c.set_ylabel("SNDR (dB)")
ax_c.legend(fontsize=8); ax_c.grid(True, alpha=0.25)

# ── Panel D: NL3 coefficient recovery ────────────────────────────
ax_d = fig.add_subplot(gs[1, 1])
ax_d.axis("off")

# Build results table
rows = []
for name in alg_names:
    lin_final  = results_lin[name][0][-1]
    full_final = results_full[name][0][-1]
    gain_nl3   = full_final - lin_final
    rows.append([f"{lin_final:.2f}",
                 f"{full_final:.2f}",
                 f"+{gain_nl3:.2f}",
                 f"{full_final - sndr_ideal:.2f}"])

tbl = ax_d.table(
    cellText  = rows,
    rowLabels = alg_names,
    colLabels = ["Lin cal (dB)", "Full cal (dB)", "NL3 gain", "vs Ideal"],
    loc="center", cellLoc="center")
tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1.3, 2.0)
ax_d.set_title("(D) NL3 Cancellation Benefit  (@ iter 100)",
               fontsize=10, fontweight="bold", pad=90)

# Add NL3 coefficient recovery info
nl3_info = "\n".join([f"  Stage {s+1}: true={FIXED_NL3[s]:.4f}  est={nl3_estimated[s]:.4f}  "
                      f"err={nl3_error[s]:.4f}"
                      for s in range(N_STAGES)])
ax_d.text(0.05, 0.08, f"NL3 Coefficient Recovery (LMS stage-2):\n{nl3_info}",
          transform=ax_d.transAxes, fontsize=8, family="monospace",
          verticalalignment="bottom",
          bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

p4 = os.path.join(SAVE_DIR, "phase4_summary.png")
plt.savefig(p4, dpi=150, bbox_inches="tight"); plt.show()
print(f"Saved -> {p4}")


# ================================================================
#  PRINTED SUMMARY
# ================================================================
print("\n" + "=" * 70)
print(f"  Phase 4 Summary  --  Final SNDR at iteration {N_ITER}")
print("=" * 70)
print(f"  {'':30}  {'Linear':>10}  {'Full':>10}  {'NL3 gain':>10}")
print("-" * 70)
for name in alg_names:
    lin  = results_lin[name][0][-1]
    full = results_full[name][0][-1]
    print(f"  {name:<30}  {lin:>10.2f}  {full:>10.2f}  {full-lin:>+10.2f} dB")
print("-" * 70)
print(f"  {'Ideal (no errors)':30}  {'---':>10}  {sndr_ideal:>10.2f}  {'ref':>10}")
print(f"  {'NL3 only (no offset/gain)':30}  {sndr_nl_only:>10.2f}  {'---':>10}  {'':>10}")
print(f"  {'No calibration':30}  {sndr_nocal:>10.2f}  {sndr_nocal:>10.2f}  {'0.00':>10} dB")
print("=" * 70)
print(f"\n  Two-stage background calibration (LMS):")
print(f"    Stage 1 (linear, {N_ITER} iter) : {bg_hist_s1[-1]:.2f} dB")
print(f"    Stage 2 (NL3 ON, {N_ITER} iter) : {bg_hist_s2[-1]:.2f} dB  "
      f"(+{bg_hist_s2[-1]-bg_hist_s1[-1]:.2f} dB from NL3 cancellation)")
print(f"    Gap to ideal after Stage 2  : {sndr_ideal - bg_hist_s2[-1]:.2f} dB")

print("\n  Key findings:")
print(f"  1. NL3 alone degrades SNDR from {sndr_ideal:.1f} -> {sndr_nl_only:.1f} dB "
      f"({sndr_ideal-sndr_nl_only:.1f} dB loss from 3rd-order distortion)")
print(f"  2. Linear calibration plateaus at ~{max(r[0][-1] for r in results_lin.values()):.1f} dB "
      f"(cannot remove HD3 harmonic)")
print(f"  3. Full calibration reaches ~{max(r[0][-1] for r in results_full.values()):.1f} dB "
      f"({max(r[0][-1] for r in results_full.values())-sndr_ideal:.1f} dB vs ideal)")
print(f"  4. Background two-stage approach reaches {bg_hist_s2[-1]:.1f} dB "
      f"without restarting calibration")
