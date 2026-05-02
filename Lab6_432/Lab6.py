"""
ECEN 432 — Lab 6: Automation of Pipelined ADC Calibration
=========================================================
Phase 1: Base Pipeline ADC Model, Non-Idealities, and Monte Carlo SNDR

Architecture
------------
  • 4-stage pipeline ADC
  • 2 bits per stage, no redundancy  →  8 bits total
  • Each stage: 2-bit flash sub-ADC → sub-DAC → residue amplifier (gain = 4)
  • Comparator thresholds: −Vref/2, 0, +Vref/2  (3 comparators per stage)
  • Sub-DAC levels (bin midpoints): −3/4, −1/4, +1/4, +3/4  (× Vref)

Non-idealities modelled
-----------------------
  • Comparator offsets  : additive error on each threshold, N(0, σ_off)
  • Gain error          : multiplicative error on residue amplifier, N(0, σ_g)

Outputs
-------
  • (A) Ideal ADC output spectrum
  • (B) Non-ideal ADC output spectrum (single random draw)
  • (C) SNDR histogram over 100 Monte Carlo runs
  • (D) SNDR trace per Monte Carlo run with mean ± 1σ band
  • Saved to  phase1_results.png  in the script directory
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ================================================================
#  CONFIGURATION
# ================================================================
np.random.seed(42)

VREF           = 1.0          # Reference voltage; input range is [−VREF, +VREF]
N_STAGES       = 4            # Pipeline stages
BITS_STAGE     = 2            # Bits resolved per stage (no redundancy)
TOTAL_BITS     = N_STAGES * BITS_STAGE        # 8 total bits
STAGE_GAIN     = float(2 ** BITS_STAGE)       # Residue-amplifier gain = 4
N_COMP         = 3            # Comparators per 2-bit flash (= 2^bits − 1)

N_SAMPLES      = 4096         # FFT record length (power of 2)
INPUT_FREQ_BIN = 97           # Prime bin → coherent sampling, no spectral leakage
INPUT_AMP      = 0.9          # Amplitude as fraction of VREF  (~−0.9 dBFS)

OFFSET_STD     = 0.030        # Comparator offset standard deviation  [V]
GAIN_STD       = 0.030        # Stage gain error standard deviation    [V/V]
N_MC_RUNS      = 100          # Monte Carlo trials

import os
SAVE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "phase1_results.png")

# ================================================================
#  PIPELINE ADC CORE
# ================================================================

# Ideal 2-bit flash comparator thresholds for input range [−VREF, +VREF]
#   3 equally spaced thresholds divide [−1, +1] into 4 bins
BASE_THRESH = np.array([-VREF / 2.0, 0.0, VREF / 2.0])

# Sub-DAC reconstruction levels = midpoint of each quantization bin
DAC_LEVELS = np.array([
    -3.0 * VREF / 4.0,   # Code 0  ->  Vin in [-1.0,  -0.5)
    -1.0 * VREF / 4.0,   # Code 1  ->  Vin in [-0.5,   0.0)
    +1.0 * VREF / 4.0,   # Code 2  ←  Vin ∈ [ 0.0,  +0.5)
    +3.0 * VREF / 4.0,   # Code 3  ←  Vin ∈ [+0.5,  +1.0)
])


def flash_2bit(vin: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """
    2-bit flash sub-ADC.

    Counts how many of the 3 comparator thresholds the input exceeds
    (thermometer → binary).  Vectorised over N samples.

    Parameters
    ----------
    vin        : (N,)  stage input voltages
    thresholds : (3,)  comparator thresholds (including any offset / knob)

    Returns
    -------
    codes : (N,)  integer codes in {0, 1, 2, 3}
    """
    return np.sum(vin[:, None] > thresholds[None, :], axis=1).astype(np.int32)


def pipeline_stage(vin: np.ndarray,
                   net_comp_offsets: np.ndarray,
                   net_gain_error: float) -> tuple:
    """
    One pipeline stage: flash sub-ADC → sub-DAC → residue amplifier.

    The residue is guaranteed to stay within [−VREF, +VREF] for an ideal
    stage; any deviation is due to the net gain error.

    Parameters
    ----------
    vin              : (N,)  stage input, nominally in [−VREF, +VREF]
    net_comp_offsets : (3,)  effective comparator offsets
                             = physical_offset − calibration_knob
    net_gain_error   : float effective gain error
                             = physical_alpha − calibration_knob

    Returns
    -------
    code    : (N,)  2-bit sub-ADC codes
    residue : (N,)  residue voltage = (vin − vdac) × gain × (1 + net_gain_error)
    """
    thresholds = BASE_THRESH + net_comp_offsets
    code       = flash_2bit(vin, thresholds)
    vdac       = DAC_LEVELS[code]
    residue    = (vin - vdac) * STAGE_GAIN * (1.0 + net_gain_error)
    return code, residue


def pipeline_adc(vin,
                 comp_offsets,
                 gain_errors,
                 comp_knobs=None,
                 gain_knobs=None):
    """
    Full 4-stage pipeline ADC.

    Parameters
    ----------
    vin          : (N,)            input signal, range [−VREF, +VREF]
    comp_offsets : (N_STAGES, 3)   physical comparator offsets       [V]
    gain_errors  : (N_STAGES,)     physical stage gain errors         [V/V]
    comp_knobs   : (N_STAGES, 3)   calibration knobs on comparators   (default 0)
    gain_knobs   : (N_STAGES,)     calibration knobs on gain stages   (default 0)

    Returns
    -------
    digital_out : (N,)            integer codes in [0 … 4^N_STAGES − 1]
    all_codes   : (N_STAGES, N)   per-stage sub-ADC codes for inspection
    """
    if comp_knobs is None:
        comp_knobs = np.zeros_like(comp_offsets)
    if gain_knobs is None:
        gain_knobs = np.zeros_like(gain_errors)

    N         = len(vin)
    buf       = vin.copy()
    all_codes = np.zeros((N_STAGES, N), dtype=np.int32)

    for s in range(N_STAGES):
        # Net error seen by stage s = physical impairment minus calibration knob
        net_comp = comp_offsets[s] - comp_knobs[s]
        net_gain = gain_errors[s]  - gain_knobs[s]

        code, residue = pipeline_stage(buf, net_comp, net_gain)
        all_codes[s]  = code

        # Clip residue to [−VREF, +VREF] before passing to the next stage.
        # Without redundancy, over-range residues would cause catastrophic errors.
        buf = np.clip(residue, -VREF, VREF)

    # Build the final N-bit integer output: Stage 1 = MSB, Stage 4 = LSB
    # Weights: [4^3, 4^2, 4^1, 4^0] = [64, 16, 4, 1]
    weights     = np.array([4 ** (N_STAGES - 1 - s)
                             for s in range(N_STAGES)], dtype=np.int64)
    digital_out = (all_codes.astype(np.int64) * weights[:, None]).sum(axis=0)

    return digital_out, all_codes


# ================================================================
#  SIGNAL GENERATION
# ================================================================

def gen_sine(n_samples=N_SAMPLES,
             amplitude=INPUT_AMP,
             freq_bin=INPUT_FREQ_BIN):
    """
    Coherent sinusoidal test input.

    Using a prime number for freq_bin ensures exactly an integer number of
    cycles in the record (coherent sampling), giving a clean FFT with no
    spectral leakage.

    Amplitude is set slightly below VREF to avoid hard clipping.
    """
    t = np.arange(n_samples, dtype=float)
    return amplitude * VREF * np.sin(2.0 * np.pi * freq_bin / n_samples * t)


# ================================================================
#  SNDR / ENOB UTILITIES
# ================================================================

def codes_to_normalized(digital_out):
    """
    Map integer codes  [0 … 4^N_STAGES − 1]  to  [−1, +1].

    Centres the range at 0 so DC content is minimal for a symmetric input.
    """
    half = float(4 ** N_STAGES) / 2.0    # = 128.0 for 8 bits
    return (digital_out.astype(float) - half) / half


def compute_sndr(digital_out):
    """
    Compute SNDR (dB) via the Hann-windowed FFT method.

    Steps
    -----
    1. Normalise integer codes to [−1, +1].
    2. Apply Hann window to reduce spectral leakage.
    3. Compute the one-sided power spectrum.
    4. Locate the fundamental bin (highest non-DC peak).
    5. SNDR = 10·log10( P_signal / P_noise_and_distortion )
       where P_N+D = P_total − P_DC − P_signal.

    A ±3-bin guard band around the fundamental captures any residual
    window leakage without masking nearby harmonics.
    """
    x      = codes_to_normalized(digital_out)
    window = np.hanning(len(x))
    xw     = x * window

    mag   = np.abs(np.fft.rfft(xw))
    power = mag ** 2

    # Fundamental: largest bin, excluding DC (bin 0)
    fund  = int(np.argmax(power[1:])) + 1

    # Signal power: fundamental ± 3 bins
    lo    = max(1, fund - 3)
    hi    = min(len(power) - 1, fund + 3)
    P_sig = float(np.sum(power[lo : hi + 1]))

    # Noise + distortion = total (excl. DC) minus signal cluster
    P_nd  = float(np.sum(power[1:])) - P_sig

    if P_nd <= 0.0:
        return 100.0          # Numerically ideal — shouldn't occur in practice

    return 10.0 * np.log10(P_sig / P_nd)


def sndr_to_enob(sndr_db):
    """ENOB = (SNDR − 1.76) / 6.02"""
    return (sndr_db - 1.76) / 6.02


def get_spectrum_dbfs(digital_out):
    """
    Return (normalised_freqs, power_dBFS) for use in spectrum plots.

    0 dBFS corresponds to a full-scale (amplitude = VREF) sine wave.
    """
    x      = codes_to_normalized(digital_out)
    window = np.hanning(len(x))
    mag    = np.abs(np.fft.rfft(x * window))
    # Normalise: peak of full-scale sine after Hann window ≈ N/2
    pwr_db = 20.0 * np.log10(mag / (len(x) / 2.0) + 1e-15)
    freqs  = np.fft.rfftfreq(len(x))
    return freqs, pwr_db


# ================================================================
#  PHASE 1a — IDEAL ADC  (sanity check)
# ================================================================
vin = gen_sine()

dout_ideal, _ = pipeline_adc(vin,
                              comp_offsets=np.zeros((N_STAGES, N_COMP)),
                              gain_errors =np.zeros(N_STAGES))
sndr_ideal = compute_sndr(dout_ideal)
enob_ideal = sndr_to_enob(sndr_ideal)

print("=" * 62)
print("  ECEN 432  Lab 6  —  Phase 1 Results")
print("=" * 62)
print(f"\n[1a]  Ideal ADC  (zero offsets, zero gain errors)")
print(f"      SNDR  = {sndr_ideal:.2f} dB")
print(f"      ENOB  = {enob_ideal:.2f} bits")
print(f"      Theory: {TOTAL_BITS}-bit max ~= {6.02*TOTAL_BITS+1.76:.1f} dB")

# ================================================================
#  PHASE 1b — SINGLE RUN WITH NON-IDEALITIES
# ================================================================
off_1b  = np.random.normal(0.0, OFFSET_STD, (N_STAGES, N_COMP))
gain_1b = np.random.normal(0.0, GAIN_STD,   N_STAGES)

dout_nonideal, _ = pipeline_adc(vin,
                                 comp_offsets=off_1b,
                                 gain_errors =gain_1b)
sndr_nonideal = compute_sndr(dout_nonideal)
enob_nonideal = sndr_to_enob(sndr_nonideal)

print(f"\n[1b]  Non-ideal ADC - single random draw")
print(f"      std_offset = {OFFSET_STD*1000:.0f} mV,  "
      f"std_gain = {GAIN_STD*1000:.0f} mV/V")
print(f"      SNDR  = {sndr_nonideal:.2f} dB")
print(f"      ENOB  = {enob_nonideal:.2f} bits")
print(f"      Degradation vs ideal = {sndr_ideal - sndr_nonideal:.2f} dB")

# Print the actual offset / gain values drawn so the result is reproducible
print(f"\n      Comparator offsets drawn (mV):")
for s in range(N_STAGES):
    vals = ", ".join(f"{v*1000:+6.1f}" for v in off_1b[s])
    print(f"        Stage {s+1}: [{vals}]")
print(f"      Gain errors drawn (mV/V):")
vals = ", ".join(f"{v*1000:+6.1f}" for v in gain_1b)
print(f"        [{vals}]")

# ================================================================
#  PHASE 1c — 100-RUN MONTE CARLO
# ================================================================
print(f"\n[1c]  Running {N_MC_RUNS}-run Monte Carlo ...", flush=True)

sndr_mc = np.empty(N_MC_RUNS)
for run in range(N_MC_RUNS):
    off   = np.random.normal(0.0, OFFSET_STD, (N_STAGES, N_COMP))
    gain  = np.random.normal(0.0, GAIN_STD,   N_STAGES)
    d, _  = pipeline_adc(vin, off, gain)
    sndr_mc[run] = compute_sndr(d)

mu  = float(np.mean(sndr_mc))
sig = float(np.std(sndr_mc))

print(f"      Mean SNDR = {mu:.2f} dB   (std = {sig:.2f} dB)")
print(f"      Mean ENOB = {sndr_to_enob(mu):.2f} bits")
print(f"      Min  SNDR = {sndr_mc.min():.2f} dB")
print(f"      Max  SNDR = {sndr_mc.max():.2f} dB")
print(f"      Avg degradation vs ideal = {sndr_ideal - mu:.2f} dB")

# ================================================================
#  PLOTS
# ================================================================
freq_id, pwr_id = get_spectrum_dbfs(dout_ideal)
freq_ni, pwr_ni = get_spectrum_dbfs(dout_nonideal)

ideal_floor_dbfs = -(6.02 * TOTAL_BITS + 1.76)   # ≈ −49.9 dBFS

fig = plt.figure(figsize=(15, 10))
fig.suptitle(
    f"ECEN 432  Lab 6  —  Phase 1: 4-Stage Pipeline ADC Model\n"
    f"{N_STAGES} stages × {BITS_STAGE} bits/stage, no redundancy → {TOTAL_BITS} bits total  |  "
    f"Input: {INPUT_AMP:.0%} FS sinusoid,  N = {N_SAMPLES} samples",
    fontsize=12, fontweight="bold", y=0.995,
)
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.36)

# ── Panel (A): Ideal ADC output spectrum ────────────────────────
ax = fig.add_subplot(gs[0, 0])
ax.plot(freq_id, pwr_id, color="steelblue", lw=0.75, label="ADC output")
ax.axhline(ideal_floor_dbfs, color="silver", ls="--", lw=1.2,
           label=f"Ideal {TOTAL_BITS}-bit floor  ({ideal_floor_dbfs:.0f} dBFS)")
ax.set_title(
    f"(A)  Ideal ADC — Output Spectrum\n"
    f"SNDR = {sndr_ideal:.1f} dB   ENOB = {enob_ideal:.2f} bits",
    fontsize=10, fontweight="bold",
)
ax.set_xlabel("Normalised Frequency   f / fs")
ax.set_ylabel("Power  (dBFS)")
ax.set_xlim(0, 0.5)
ax.set_ylim(-115, 5)
ax.legend(fontsize=8, loc="lower right")
ax.grid(True, alpha=0.25)

# ── Panel (B): Non-ideal ADC output spectrum ────────────────────
ax = fig.add_subplot(gs[0, 1])
ax.plot(freq_ni, pwr_ni, color="tomato", lw=0.75, label="ADC output")
ax.axhline(ideal_floor_dbfs, color="silver", ls="--", lw=1.2,
           label=f"Ideal {TOTAL_BITS}-bit floor")
ax.set_title(
    f"(B)  Non-Ideal ADC — Output Spectrum  (single run)\n"
    f"σ_offset = {OFFSET_STD*1000:.0f} mV,  "
    f"σ_gain = {GAIN_STD*1000:.0f} mV/V\n"
    f"SNDR = {sndr_nonideal:.1f} dB   ENOB = {enob_nonideal:.2f} bits",
    fontsize=10, fontweight="bold",
)
ax.set_xlabel("Normalised Frequency   f / fs")
ax.set_ylabel("Power  (dBFS)")
ax.set_xlim(0, 0.5)
ax.set_ylim(-115, 5)
ax.legend(fontsize=8, loc="lower right")
ax.grid(True, alpha=0.25)

# ── Panel (C): Monte Carlo SNDR histogram ───────────────────────
ax = fig.add_subplot(gs[1, 0])
ax.hist(sndr_mc, bins=20, color="mediumseagreen",
        edgecolor="white", alpha=0.88, zorder=3)
ax.axvline(mu,        color="darkgreen",  ls="-",  lw=2.5, zorder=4,
           label=f"Mean = {mu:.1f} dB")
ax.axvline(mu - sig,  color="darkgreen",  ls=":",  lw=1.5, alpha=0.75, zorder=4)
ax.axvline(mu + sig,  color="darkgreen",  ls=":",  lw=1.5, alpha=0.75, zorder=4,
           label=f"±1σ = ±{sig:.1f} dB")
ax.axvline(sndr_ideal, color="steelblue", ls="--", lw=2.0, zorder=4,
           label=f"Ideal = {sndr_ideal:.1f} dB")
ax.set_title(
    f"(C)  SNDR Distribution  ({N_MC_RUNS} Monte Carlo Runs)\n"
    f"Mean ENOB = {sndr_to_enob(mu):.2f} bits   "
    f"Avg degradation = {sndr_ideal - mu:.1f} dB",
    fontsize=10, fontweight="bold",
)
ax.set_xlabel("SNDR  (dB)")
ax.set_ylabel("Count")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.25, zorder=0)

# ── Panel (D): SNDR per run ──────────────────────────────────────
ax = fig.add_subplot(gs[1, 1])
runs = np.arange(1, N_MC_RUNS + 1)
ax.plot(runs, sndr_mc, color="coral", lw=0.9, alpha=0.75,
        zorder=2, label="Per-run SNDR")
ax.fill_between(runs, mu - sig, mu + sig,
                alpha=0.18, color="darkred", zorder=1,
                label=f"±1σ band  ({sig:.1f} dB)")
ax.axhline(mu,          color="darkred",   ls="-",  lw=2.2, zorder=3,
           label=f"Mean = {mu:.1f} dB")
ax.axhline(sndr_ideal,  color="steelblue", ls="--", lw=1.8, zorder=3,
           label=f"Ideal = {sndr_ideal:.1f} dB")
ax.set_title(
    f"(D)  SNDR vs. Monte Carlo Run\n"
    f"σ_offset = {OFFSET_STD*1000:.0f} mV,  σ_gain = {GAIN_STD*1000:.0f} mV/V",
    fontsize=10, fontweight="bold",
)
ax.set_xlabel("Run  #")
ax.set_ylabel("SNDR  (dB)")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.25)

plt.savefig(SAVE_PATH, dpi=150, bbox_inches="tight")
plt.show()

print(f"\nFigure saved -> {SAVE_PATH}")
print("\n--- Phase 1 Summary ---")
print(f"   Ideal SNDR              :  {sndr_ideal:.2f} dB   ENOB = {enob_ideal:.2f} bits")
print(f"   Non-ideal SNDR (1 run)  :  {sndr_nonideal:.2f} dB   ENOB = {enob_nonideal:.2f} bits")
print(f"   Monte Carlo mean SNDR   :  {mu:.2f} dB  +/- {sig:.2f} dB")
print(f"   Monte Carlo mean ENOB   :  {sndr_to_enob(mu):.2f} bits")
print(f"   Average degradation     :  {sndr_ideal - mu:.2f} dB")
print("------------------------------------------------------")
