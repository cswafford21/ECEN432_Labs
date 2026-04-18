"""
ECEN 432 – LAB 5: Pipelined ADC
Sections:
  1. 2.5-bit Flash ADC with 1-bit interstage redundancy (7 comparators)
  2. Multiplying DAC (MDAC)
  3. Residue Amplifier
  4. 3-Stage Pipelined ADC

Architecture notes
------------------
2.5-bit + 1-bit redundancy → 7 comparators (3-bit sub-ADC), VLSB = VFS/8.
Each pipeline stage COMMITS 2 bits (c = d // 2 ∈ {0,1,2,3}):
  VDAC = c * VFS/4   →   residue = G*(Vin − VDAC) ∈ [0, VFS)   ✓
3 stages × 2 bits = 6-bit pipeline (codes 0..63).

Without redundancy: 3 comparators at VFS/4, VFS/2, 3VFS/4 (2-bit sub-ADC),
  VDAC = d * VFS/4 directly.  Same 6-bit combination.  No error correction.

Coherent single-tone: M=397 (prime → coprime with N_S=2¹²), fin = M*Fs/N_S ≈ 96.9 kHz.
SNDR: signal power = SUM of ±4 bins around peak; noise = all other bins.
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

import numpy as np
import matplotlib.pyplot as plt

# ── Global parameters ──────────────────────────────────────────────────────────
VFS   = 1.0          # full-scale voltage (V)
GAIN  = 4.0          # inter-stage gain (G = 2^2 → resolves 2 bits/stage)
N_PT  = 10000        # ramp sweep points

Fs    = 1e6          # sample rate (Hz)
N_S   = 4096         # FFT / signal length
M_SIN = 397          # coherent bin index; 397 is prime → coprime with N_S=2^12
fin   = M_SIN * Fs / N_S   # ≈ 96,923 Hz  (coherent → no spectral leakage)

t      = np.arange(N_S) / Fs
window = np.hanning(N_S)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 – 2.5-bit Flash ADC with 1-bit interstage redundancy
# ══════════════════════════════════════════════════════════════════════════════
N_CMP   = 7                                     # comparators (3-bit sub-ADC → 1-bit redundancy)
VLSB_FL = VFS / (N_CMP + 1)                    # = VFS/8 = 125 mV
VREF_FL = np.arange(1, N_CMP + 1) * VLSB_FL   # [VFS/8, 2VFS/8, …, 7VFS/8]
N_CODES = N_CMP + 1                             # 8 output codes (0..7)


def flash_ideal(vin, vref=None):
    """Ideal thermometer flash ADC. Returns integer code 0..len(vref)."""
    vref = VREF_FL if vref is None else vref
    vin  = np.atleast_1d(np.asarray(vin, dtype=float))
    return (vin[:, None] >= vref[None, :]).sum(axis=1)


def flash_nonideal(vin, voffset=0.0, gain_err=0.0, alpha2=0.0, alpha3=0.0,
                   vref=None, seed=None, random_per_cmp=False):
    """
    Non-ideal flash ADC.
    Comparator effective input: Veff = (1+gain_err)*Vin + voffset + α₂Vin² + α₃Vin³
    compared against each reference.
    If random_per_cmp=True, draw independent random non-idealities per comparator
    (used for Section 1d/1g Monte-Carlo).  Otherwise scalars apply uniformly.
    """
    vref = VREF_FL if vref is None else vref
    vin  = np.atleast_1d(np.asarray(vin, dtype=float))
    n_c  = len(vref)
    if random_per_cmp:
        rng_l = np.random.default_rng(seed)
        voffset  = rng_l.uniform(-0.05 * VFS,    0.05 * VFS,    n_c)
        gain_err = rng_l.uniform(-0.02,            0.02,          n_c)
        alpha2   = rng_l.uniform(-0.05 / VFS**2,  0.05 / VFS**2, n_c)
        alpha3   = rng_l.uniform(-0.02 / VFS**3,  0.02 / VFS**3, n_c)
    veff = ((1 + gain_err) * vin[:, None]
            + voffset
            + alpha2 * vin[:, None]**2
            + alpha3 * vin[:, None]**3)
    return (veff >= vref[None, :]).sum(axis=1)


# ── 1b: Transfer characteristic ───────────────────────────────────────────────
vin_sweep  = np.linspace(0, VFS, N_PT)
d_ideal    = flash_ideal(vin_sweep)
# Mid-tread reconstruction: centre of each bin → error ∈ (−VLSB/2, +VLSB/2)
vout_ideal = (d_ideal + 0.5) * VLSB_FL

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(vin_sweep, vout_ideal, label='ADC output (mid-tread)')
ax.plot([0, VFS], [0, VFS], 'r--', label='Ideal y = x')
ax.set_xlabel('Input Voltage (V)')
ax.set_ylabel('Reconstructed Voltage (V)')
ax.set_title(f'1b – 2.5-bit Flash ADC Transfer (7 comparators, VLSB = {VLSB_FL*1e3:.0f} mV)')
ax.legend(); ax.grid(True)
plt.tight_layout(); plt.savefig('Q1b_transfer.png', dpi=120); plt.show()

# ── 1c: Quantization error ────────────────────────────────────────────────────
q_err = vout_ideal - vin_sweep
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(vin_sweep, q_err * 1e3)
ax.axhline(+VLSB_FL / 2 * 1e3, color='r', ls='--', lw=0.9, label=f'+VLSB/2 = +{VLSB_FL/2*1e3:.1f} mV')
ax.axhline(-VLSB_FL / 2 * 1e3, color='r', ls='--', lw=0.9, label=f'−VLSB/2 = −{VLSB_FL/2*1e3:.1f} mV')
ax.set_xlabel('Input Voltage (V)')
ax.set_ylabel('Quantization Error (mV)')
ax.set_title(f'1c – Quantization Error  [min={q_err.min()*1e3:.1f} mV, max={q_err.max()*1e3:.1f} mV]')
ax.legend(); ax.grid(True)
plt.tight_layout(); plt.savefig('Q1c_qerror.png', dpi=120); plt.show()
print(f"[1c] Qerr  min={q_err.min()*1e3:.2f} mV   max={q_err.max()*1e3:.2f} mV   (expect ≈ ±{VLSB_FL/2*1e3:.1f} mV)")

# ── 1d: 100 Monte-Carlo transfer curves ──────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(vin_sweep, vout_ideal, 'k', lw=2, label='Ideal', zorder=5)
for k in range(100):
    d_ni = flash_nonideal(vin_sweep, seed=k, random_per_cmp=True)
    ax.plot(vin_sweep, (d_ni + 0.5) * VLSB_FL, alpha=0.12, color='steelblue', lw=0.7)
ax.set_xlabel('Input Voltage (V)')
ax.set_ylabel('Reconstructed Voltage (V)')
ax.set_title('1d – ADC Transfer: 100 Monte-Carlo Runs')
ax.legend(); ax.grid(True)
plt.tight_layout(); plt.savefig('Q1d_mc.png', dpi=120); plt.show()

# ── 1e: DNL / INL under offset-only comparator errors ────────────────────────
np.random.seed(0)
voff_1e = np.random.uniform(-0.05 * VFS, 0.05 * VFS, N_CMP)
d_1e    = flash_nonideal(vin_sweep, voffset=voff_1e)   # uniform offset, scalar → array

# Histogram counts per code bin
counts = np.array([np.sum(d_1e == c) for c in range(N_CODES)], dtype=float)
# DNL[k] = (actual_width / ideal_width) − 1
# With uniform ramp over VFS, ideal count per code = N_PT / N_CODES
dnl = counts * N_CODES / N_PT - 1.0   # in LSBs
inl = np.cumsum(dnl)                   # in LSBs

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].bar(range(N_CODES), dnl, color='steelblue', edgecolor='k')
axes[0].axhline(0, color='r', lw=1)
axes[0].axhline(-1, color='orange', ls='--', lw=0.9, label='−1 LSB (missing code)')
axes[0].set_xlabel('Code'); axes[0].set_ylabel('DNL (LSB)'); axes[0].set_title('1e – DNL')
axes[0].legend(); axes[0].grid(True)
axes[1].bar(range(N_CODES), inl, color='coral', edgecolor='k')
axes[1].axhline(0, color='r', lw=1)
axes[1].set_xlabel('Code'); axes[1].set_ylabel('INL (LSB)'); axes[1].set_title('1e – INL')
axes[1].grid(True)
plt.tight_layout(); plt.savefig('Q1e_dnl_inl.png', dpi=120); plt.show()
print(f"[1e] DNL  min={dnl.min():.3f}  max={dnl.max():.3f} LSB  |  INL  min={inl.min():.3f}  max={inl.max():.3f} LSB")

# ── Shared PSD / SNDR utilities ───────────────────────────────────────────────
def compute_psd(sig):
    """Windowed PSD (Hanning). Returns (freq_array, power_spectrum)."""
    w  = np.hanning(len(sig))
    sp = np.fft.rfft((sig - sig.mean()) * w)
    ps = np.abs(sp)**2 / np.sum(w**2)
    fr = np.fft.rfftfreq(len(sig), 1.0 / Fs)
    return fr, ps


def sndr_from_psd(ps, n_excl=4):
    """
    SNDR: sum ±n_excl bins around signal peak as signal power; rest is noise.
    Using a window of bins handles Hanning main-lobe spread correctly.
    """
    sb  = int(np.argmax(ps[1:])) + 1
    lo  = max(1, sb - n_excl)
    hi  = min(len(ps) - 1, sb + n_excl)
    sig = ps[lo:hi + 1].sum()
    nps = ps.copy(); nps[lo:hi + 1] = 0.0
    noise = nps[1:].sum()
    if noise <= 0:
        noise = 1e-300
    return 10.0 * np.log10(sig / noise)


# ── 1f: Single-tone SNDR / ENOB ───────────────────────────────────────────────
# Coherent sine centred at VFS/2, amplitude 0.45·VFS → spans [0.05, 0.95] V
vin_tone = 0.45 * VFS * np.sin(2 * np.pi * fin * t) + 0.5 * VFS
d_tone   = flash_ideal(vin_tone)
vq_tone  = (d_tone + 0.5) * VLSB_FL

fig, ax = plt.subplots(figsize=(9, 3))
ax.plot(t[:300] * 1e6, vin_tone[:300], label='Input')
ax.plot(t[:300] * 1e6, vq_tone[:300],  label='ADC output')
ax.set_xlabel('Time (µs)'); ax.legend(); ax.grid(True)
ax.set_title(f'1f – Single-tone (fin = {fin/1e3:.1f} kHz, coherent)')
plt.tight_layout(); plt.savefig('Q1f_waveform.png', dpi=120); plt.show()

fr, ps_1f = compute_psd(vq_tone)
SNDR_1f   = sndr_from_psd(ps_1f)
ENOB_1f   = (SNDR_1f - 1.76) / 6.02

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(fr / 1e3, 10 * np.log10(ps_1f + 1e-300))
ax.set_xlabel('Frequency (kHz)'); ax.set_ylabel('PSD (dBV²)')
ax.set_title(f'1f – PSD   SNDR = {SNDR_1f:.1f} dB   ENOB = {ENOB_1f:.2f} bits')
ax.grid(True)
plt.tight_layout(); plt.savefig('Q1f_psd.png', dpi=120); plt.show()
print(f"[1f] SNDR={SNDR_1f:.2f} dB  ENOB={ENOB_1f:.2f} bits  (ideal 3-bit → {6.02*3+1.76:.1f} dB)")

# ── 1g: 50-run Monte Carlo SNDR/ENOB – WITH vs WITHOUT redundancy ─────────────
# With redundancy:    7 comparators (3-bit sub-ADC), VLSB = VFS/8, 8 output levels
# Without redundancy: 3 comparators (2-bit sub-ADC), VLSB = VFS/4, 4 output levels
# Same random non-ideality magnitude applied to each comparator in both cases.
# The extra comparators in the redundant architecture mean:
#   (a) finer quantization → higher baseline SNDR
#   (b) each comparator's offset affects a narrower input slice → less SNDR spread

VREF_NR_1g = np.array([VFS / 4, VFS / 2, 3 * VFS / 4])   # 3-comp, no redundancy
VLSB_NR_1g = VFS / 4


def _sndr_redund(vin_s, seed=None):
    """7-comp WITH redundancy: full 3-bit output (8 levels)."""
    d = (flash_nonideal(vin_s, seed=seed, random_per_cmp=True)
         if seed is not None else flash_ideal(vin_s))
    _, ps = compute_psd((d + 0.5) * VLSB_FL)
    return sndr_from_psd(ps)


def _sndr_noredund(vin_s, seed=None):
    """3-comp WITHOUT redundancy: 2-bit output (4 levels)."""
    d = (flash_nonideal(vin_s, vref=VREF_NR_1g, seed=seed, random_per_cmp=True)
         if seed is not None else flash_ideal(vin_s, vref=VREF_NR_1g))
    _, ps = compute_psd((d + 0.5) * VLSB_NR_1g)
    return sndr_from_psd(ps)


sndr_mc_r  = [_sndr_redund(vin_tone,   seed=s) for s in range(50)]
sndr_mc_nr = [_sndr_noredund(vin_tone, seed=s) for s in range(50)]
sndr_id_r  = _sndr_redund(vin_tone)
sndr_id_nr = _sndr_noredund(vin_tone)
enob_mc_r  = [(s - 1.76) / 6.02 for s in sndr_mc_r]
enob_mc_nr = [(s - 1.76) / 6.02 for s in sndr_mc_nr]
enob_id_r  = (sndr_id_r  - 1.76) / 6.02
enob_id_nr = (sndr_id_nr - 1.76) / 6.02

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].hist(sndr_mc_r,  bins=12, alpha=0.7, color='steelblue',   edgecolor='k', label='With redundancy (7 comp)')
axes[0].hist(sndr_mc_nr, bins=12, alpha=0.7, color='darkorange',  edgecolor='k', label='No redundancy (3 comp)')
axes[0].axvline(sndr_id_r,  color='navy',        lw=2, ls='--', label=f'Ideal (redund)    = {sndr_id_r:.1f} dB')
axes[0].axvline(sndr_id_nr, color='saddlebrown', lw=2, ls='--', label=f'Ideal (no redund) = {sndr_id_nr:.1f} dB')
axes[0].set_xlabel('SNDR (dB)'); axes[0].set_title('1g – SNDR Histogram (50 MC runs)')
axes[0].legend(fontsize=7); axes[0].grid(True)

axes[1].hist(enob_mc_r,  bins=12, alpha=0.7, color='steelblue',  edgecolor='k', label='With redundancy')
axes[1].hist(enob_mc_nr, bins=12, alpha=0.7, color='darkorange', edgecolor='k', label='No redundancy')
axes[1].axvline(enob_id_r,  color='navy',        lw=2, ls='--', label=f'Ideal (redund)    = {enob_id_r:.2f} bits')
axes[1].axvline(enob_id_nr, color='saddlebrown', lw=2, ls='--', label=f'Ideal (no redund) = {enob_id_nr:.2f} bits')
axes[1].set_xlabel('ENOB (bits)'); axes[1].set_title('1g – ENOB Histogram')
axes[1].legend(fontsize=7); axes[1].grid(True)
plt.tight_layout(); plt.savefig('Q1g_mc_hist.png', dpi=120); plt.show()

# DNL / INL comparison (offset-only, same seed as 1e)
np.random.seed(0)
voff_nr_1g = np.random.uniform(-0.05 * VFS, 0.05 * VFS, 3)
d_nr_1g    = flash_nonideal(vin_sweep, vref=VREF_NR_1g, voffset=voff_nr_1g)
cnt_nr_1g  = np.array([np.sum(d_nr_1g == c) for c in range(4)], dtype=float)
dnl_nr_1g  = cnt_nr_1g * 4 / N_PT - 1.0
inl_nr_1g  = np.cumsum(dnl_nr_1g)

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle('1g – DNL/INL: With Redundancy (7 comp) vs Without (3 comp)', fontsize=12)
axes[0, 0].bar(range(N_CODES), dnl, color='steelblue', edgecolor='k')
axes[0, 0].axhline(0, color='r', lw=1); axes[0, 0].set_title('DNL – With Redundancy')
axes[0, 0].set_xlabel('Code'); axes[0, 0].set_ylabel('DNL (LSB)'); axes[0, 0].grid(True)
axes[0, 1].bar(range(N_CODES), inl, color='steelblue', edgecolor='k')
axes[0, 1].axhline(0, color='r', lw=1); axes[0, 1].set_title('INL – With Redundancy')
axes[0, 1].set_xlabel('Code'); axes[0, 1].set_ylabel('INL (LSB)'); axes[0, 1].grid(True)
axes[1, 0].bar(range(4), dnl_nr_1g, color='darkorange', edgecolor='k')
axes[1, 0].axhline(0, color='r', lw=1); axes[1, 0].set_title('DNL – No Redundancy')
axes[1, 0].set_xlabel('Code'); axes[1, 0].set_ylabel('DNL (LSB)'); axes[1, 0].grid(True)
axes[1, 1].bar(range(4), inl_nr_1g, color='darkorange', edgecolor='k')
axes[1, 1].axhline(0, color='r', lw=1); axes[1, 1].set_title('INL – No Redundancy')
axes[1, 1].set_xlabel('Code'); axes[1, 1].set_ylabel('INL (LSB)'); axes[1, 1].grid(True)
plt.tight_layout(); plt.savefig('Q1g_dnl_inl_comparison.png', dpi=120); plt.show()

print(f"[1g] With redundancy:    SNDR mean={np.mean(sndr_mc_r):.1f} dB  std={np.std(sndr_mc_r):.2f} dB  ENOB={np.mean(enob_mc_r):.2f}")
print(f"[1g] Without redundancy: SNDR mean={np.mean(sndr_mc_nr):.1f} dB  std={np.std(sndr_mc_nr):.2f} dB  ENOB={np.mean(enob_mc_nr):.2f}")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 – 2.5-bit MDAC (with redundancy)
#
# KEY: VDAC = (d // 2) * VFS/4  (4-level DAC: 0, VFS/4, VFS/2, 3VFS/4)
# This pairs codes (0,1), (2,3), (4,5), (6,7) → residue G*(Vin−VDAC) ∈ [0,VFS)
# Contrast with naïve VDAC = d*VLSB which would give residue ∈ [0, VFS/2).
# ══════════════════════════════════════════════════════════════════════════════
def mdac_residue(vin, g=GAIN):
    """Ideal MDAC. Returns (code, VDAC, amplified_residue)."""
    d    = flash_ideal(vin)
    vdac = (d // 2) * (VFS / 4.0)   # 4-level DAC
    raw  = vin - vdac                # subtracted residue
    return d, vdac, g * raw          # residue after gain ∈ [0, VFS)


d_mdac, vdac_sw, vres_sw = mdac_residue(vin_sweep)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(vin_sweep, vdac_sw)
axes[0].set_xlabel('Vin (V)'); axes[0].set_ylabel('VDAC (V)')
axes[0].set_title('2a – MDAC 4-level DAC output'); axes[0].grid(True)
axes[1].plot(vin_sweep, vres_sw)
axes[1].set_xlabel('Vin (V)'); axes[1].set_ylabel('G·(Vin − VDAC) (V)')
axes[1].set_title('2b – MDAC Residue (4 sawtooth cycles → [0, VFS))'); axes[1].grid(True)
plt.tight_layout(); plt.savefig('Q2_mdac.png', dpi=120); plt.show()

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 – Residue Amplifier (standalone behavioral model)
#
# Vout = (1+ε)·G·Vin + Voffset + α₂·Vin² + α₃·Vin³
# In the pipeline the input is the RAW residue (Vin − VDAC), not the full Vin.
# Here (Section 3) we test the RA in isolation with a full-range sine input.
# ══════════════════════════════════════════════════════════════════════════════
def ra_model(vin, g=GAIN, eps=0.0, voffset=0.0, alpha2=0.0, alpha3=0.0):
    return (1 + eps) * g * vin + voffset + alpha2 * vin**2 + alpha3 * vin**3


# ── 3b: Ideal transfer function ────────────────────────────────────────────────
vin_ra_sw = np.linspace(-VFS / 2, VFS / 2, N_PT)   # bipolar sweep (RA has no MDAC)
fig, ax   = plt.subplots(figsize=(7, 4))
ax.plot(vin_ra_sw, ra_model(vin_ra_sw))
ax.set_xlabel('Vin (V)'); ax.set_ylabel('Vout (V)')
ax.set_title('3b – Ideal Residue Amplifier Transfer (G = 4)')
ax.grid(True)
plt.tight_layout(); plt.savefig('Q3b_ra_transfer.png', dpi=120); plt.show()

# ── 3c: PSD of ideal RA ───────────────────────────────────────────────────────
A_ra        = 0.45 * VFS
vin_ra_tone = A_ra * np.sin(2 * np.pi * fin * t)   # no DC; output = G·A·sin(ωt) (pure tone)
vout_ra_c   = ra_model(vin_ra_tone)

fr, ps_ra_c = compute_psd(vout_ra_c)
sndr_ra_c   = sndr_from_psd(ps_ra_c)
enob_ra_c   = (sndr_ra_c - 1.76) / 6.02
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(fr / 1e3, 10 * np.log10(ps_ra_c + 1e-300))
ax.set_xlabel('Frequency (kHz)'); ax.set_ylabel('PSD (dBV²)')
ax.set_title(f'3c – Ideal RA PSD   SNDR = {sndr_ra_c:.1f} dB   ENOB = {enob_ra_c:.2f}')
ax.grid(True)
plt.tight_layout(); plt.savefig('Q3c_ra_psd.png', dpi=120); plt.show()
print(f"[3c] Ideal RA SNDR={sndr_ra_c:.1f} dB  ENOB={enob_ra_c:.2f}")

# ── 3d – non-ideal setups ─────────────────────────────────────────────────────
setups = [
    dict(eps=0.05, voffset=0.2 * VFS, alpha2=0.0,           alpha3=0.0),          # Setup 1
    dict(eps=0.05, voffset=0.3 * VFS, alpha2=0.02 / VFS**2, alpha3=0.01 / VFS**3), # Setup 2
    dict(eps=0.05, voffset=0.4 * VFS, alpha2=0.05 / VFS**2, alpha3=0.03 / VFS**3), # Setup 3
]

# ── 3e: Setup 1 – transfer characteristic ────────────────────────────────────
vout_s1 = ra_model(vin_ra_sw, **setups[0])
fig, ax  = plt.subplots(figsize=(7, 4))
ax.plot(vin_ra_sw, ra_model(vin_ra_sw), 'k--', label='Ideal')
ax.plot(vin_ra_sw, vout_s1, label='Setup 1 (ε=0.05, Voffset=0.2VFS)')
ax.set_xlabel('Vin (V)'); ax.set_ylabel('Vout (V)')
ax.set_title('3e – RA Transfer: Setup 1 vs Ideal\n(parallel shift ↑ from Voffset; steeper slope from ε>0)')
ax.legend(); ax.grid(True)
plt.tight_layout(); plt.savefig('Q3e_ra_setup1.png', dpi=120); plt.show()

# ── 3f/g: Setups 2 & 3 – PSD, SFDR, HD2, HD3 ────────────────────────────────
hd2_bin = int(round(2 * M_SIN))   # 2nd harmonic at 2·fin
hd3_bin = int(round(3 * M_SIN))   # 3rd harmonic at 3·fin


def _psd_harmonics(ax_in, vin_s, setup, label):
    vout_s    = ra_model(vin_s, **setup)
    fr_s, ps  = compute_psd(vout_s)
    pdb       = 10 * np.log10(ps + 1e-300)
    sb        = int(np.argmax(ps[1:])) + 1
    sndr_s    = sndr_from_psd(ps); enob_s = (sndr_s - 1.76) / 6.02
    # SFDR: fundamental − highest spur (exclude ±8 bins around fundamental)
    mask = np.ones(len(ps), bool); mask[max(1, sb - 8):sb + 9] = False
    sfdr_s = pdb[sb] - pdb[mask][np.argmax(ps[mask])]
    ax_in.plot(fr_s / 1e3, pdb, lw=0.9)
    if hd2_bin < len(fr_s):
        ax_in.axvline(fr_s[hd2_bin] / 1e3, color='orange', ls='--', lw=1.3,
                      label=f'HD2 @ {fr_s[hd2_bin]/1e3:.0f} kHz')
    if hd3_bin < len(fr_s):
        ax_in.axvline(fr_s[hd3_bin] / 1e3, color='red', ls='--', lw=1.3,
                      label=f'HD3 @ {fr_s[hd3_bin]/1e3:.0f} kHz')
    ax_in.set_title(f'{label}\nSNDR={sndr_s:.1f} dB  ENOB={enob_s:.2f}  SFDR={sfdr_s:.1f} dB')
    ax_in.set_xlabel('Frequency (kHz)'); ax_in.set_ylabel('PSD (dBV²)')
    ax_in.legend(fontsize=7); ax_in.grid(True)
    return sndr_s, enob_s


fig, axes = plt.subplots(1, 2, figsize=(14, 5))
_psd_harmonics(axes[0], vin_ra_tone, setups[1], '3f – Setup 2')
_psd_harmonics(axes[1], vin_ra_tone, setups[2], '3g – Setup 3')
plt.tight_layout(); plt.savefig('Q3fg_psd.png', dpi=120); plt.show()

# ── 3h: HD2 vs α₂ ────────────────────────────────────────────────────────────
a2_vals = np.linspace(-0.10 / VFS**2, 0.10 / VFS**2, 60)
hd2_dBc = []
for a2 in a2_vals:
    vout_a2 = ra_model(vin_ra_tone, **{**setups[1], 'alpha2': a2, 'alpha3': 0.0})
    _, ps_a2 = compute_psd(vout_a2)
    pdb = 10 * np.log10(ps_a2 + 1e-300)
    sb  = int(np.argmax(ps_a2[1:])) + 1
    hd2_dBc.append(pdb[hd2_bin] - pdb[sb])

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(a2_vals * VFS**2, hd2_dBc)
ax.set_xlabel('α₂ (V⁻²)'); ax.set_ylabel('HD2 re fundamental (dBc)')
ax.set_title('3h – HD2 vs α₂'); ax.grid(True)
plt.tight_layout(); plt.savefig('Q3h_hd2.png', dpi=120); plt.show()

# ── 3i: HD3 vs α₃ ────────────────────────────────────────────────────────────
a3_vals = np.linspace(-0.10 / VFS**3, 0.10 / VFS**3, 60)
hd3_dBc = []
for a3 in a3_vals:
    vout_a3 = ra_model(vin_ra_tone, **{**setups[1], 'alpha3': a3})
    _, ps_a3 = compute_psd(vout_a3)
    pdb = 10 * np.log10(ps_a3 + 1e-300)
    sb  = int(np.argmax(ps_a3[1:])) + 1
    hd3_dBc.append(pdb[hd3_bin] - pdb[sb])

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(a3_vals * VFS**3, hd3_dBc)
ax.set_xlabel('α₃ (V⁻³)'); ax.set_ylabel('HD3 re fundamental (dBc)')
ax.set_title('3i – HD3 vs α₃'); ax.grid(True)
plt.tight_layout(); plt.savefig('Q3i_hd3.png', dpi=120); plt.show()

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 – 3-Stage Pipelined ADC
# ══════════════════════════════════════════════════════════════════════════════
# 4a: Without redundancy → 3 stages × 2 bits = 6 bits committed.
#     WITH redundancy → same 6-bit committed resolution but tolerates ±1-LSB
#     (= ±VFS/8) comparator offset before the code commitment (d//2) is wrong.

VREF_NR = np.array([VFS / 4, VFS / 2, 3 * VFS / 4])   # 3-comp, 2-bit sub-ADC


def _stage_redund(vin, flash_kw=None, ra_kw=None):
    """Pipeline stage WITH redundancy.
    Sub-ADC: 7 comparators.  VDAC = (d//2)*VFS/4.  Returns (committed_2bit, residue).
    RA input = raw residue BEFORE gain.
    """
    if flash_kw is None: flash_kw = {}
    if ra_kw    is None: ra_kw    = {}
    d    = flash_nonideal(vin, **flash_kw)          # 0..7
    vdac = (d // 2) * (VFS / 4.0)                   # 4-level DAC
    raw  = vin - vdac                                # residue before gain
    vout = ra_model(raw, **ra_kw)                   # (1+ε)·G·raw + offset + nonlin
    return d // 2, np.clip(vout, 0.0, VFS)


def _stage_noredund(vin, flash_kw=None, ra_kw=None):
    """Pipeline stage WITHOUT redundancy.
    Sub-ADC: 3 comparators (2-bit).  VDAC = d*VFS/4.  Returns (code, residue).
    """
    if flash_kw is None: flash_kw = {}
    if ra_kw    is None: ra_kw    = {}
    d    = flash_nonideal(vin, vref=VREF_NR, **flash_kw)   # 0..3
    vdac = d * (VFS / 4.0)
    raw  = vin - vdac
    vout = ra_model(raw, **ra_kw)
    return d, np.clip(vout, 0.0, VFS)


def pipeline_redund(vin, sp=None):
    """3-stage pipeline WITH redundancy → 6-bit code (0..63)."""
    if sp is None: sp = [{}, {}, {}]
    c1, r1 = _stage_redund(vin, **sp[0])
    c2, r2 = _stage_redund(r1,  **sp[1])
    c3, _  = _stage_redund(r2,  **sp[2])
    return c1 * 16 + c2 * 4 + c3


def pipeline_noredund(vin, sp=None):
    """3-stage pipeline WITHOUT redundancy → 6-bit code (0..63)."""
    if sp is None: sp = [{}, {}, {}]
    d1, r1 = _stage_noredund(vin, **sp[0])
    d2, r2 = _stage_noredund(r1,  **sp[1])
    d3, _  = _stage_noredund(r2,  **sp[2])
    return d1 * 16 + d2 * 4 + d3


# ── 4b: Ramp transfer function ────────────────────────────────────────────────
dout_pipe = pipeline_redund(vin_sweep)
fig, ax   = plt.subplots(figsize=(8, 4))
ax.plot(vin_sweep, dout_pipe)
ax.set_xlabel('Input Voltage (V)'); ax.set_ylabel('Digital Output Code (0…63)')
ax.set_title('4b – 3-Stage Pipelined ADC Transfer Function (ramp, with redundancy)')
ax.grid(True)
plt.tight_layout(); plt.savefig('Q4b_pipe_transfer.png', dpi=120); plt.show()

# ── 4c: Single-tone PSD ───────────────────────────────────────────────────────
vin_pipe_tone = 0.45 * VFS * np.sin(2 * np.pi * fin * t) + 0.5 * VFS   # [0.05, 0.95] V
dout_pt       = pipeline_redund(vin_pipe_tone).astype(float)

fr_p, ps_p = compute_psd(dout_pt)
sndr_p = sndr_from_psd(ps_p); enob_p = (sndr_p - 1.76) / 6.02
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(fr_p / 1e3, 10 * np.log10(ps_p + 1e-300))
ax.set_xlabel('Frequency (kHz)'); ax.set_ylabel('PSD (dBV²)')
ax.set_title(f'4c – Pipelined ADC PSD   SNDR = {sndr_p:.1f} dB   ENOB = {enob_p:.2f} bits')
ax.grid(True)
plt.tight_layout(); plt.savefig('Q4c_pipe_psd.png', dpi=120); plt.show()
print(f"[4c] Pipeline ADC  SNDR={sndr_p:.2f} dB  ENOB={enob_p:.2f} bits  (ideal 6-bit → {6.02*6+1.76:.0f} dB)")

# ── 4d / 4e: Non-ideality sweeps (with and without redundancy) ────────────────
# Parameter sweep table from spec.  kw_key = 'flash_kw' (sub-ADC) or 'ra_kw' (RA).
sweep_defs = [
    # (x-label,                       stage, kw_key,      param_key,   lo_val,          hi_val)
    ('1st stage sub-ADC\nVoffset (V)',  0, 'flash_kw', 'voffset',   -0.4 * VFS,       0.4 * VFS),
    ('2nd stage sub-ADC\nGain err ε',  1, 'flash_kw', 'gain_err',   0.0,              0.05),
    ('3rd stage sub-ADC\nα₂ (V⁻²)',    2, 'flash_kw', 'alpha2',    -0.05 / VFS**2,   0.05 / VFS**2),
    ('1st stage RA\nGain err ε',        0, 'ra_kw',   'eps',         0.0,              0.05),
    ('2nd stage RA\nVoffset (V)',        1, 'ra_kw',   'voffset',   -0.4 * VFS,       0.4 * VFS),
    ('2nd stage RA\nα₃ (V⁻³)',          1, 'ra_kw',   'alpha3',    -0.05 / VFS**3,   0.05 / VFS**3),
]

N_SW = 40


def _sweep_sndr(pipe_fn, stage_i, kw_key, param_key, lo, hi):
    """Sweep one parameter over [lo, hi], compute SNDR at each step."""
    vals      = np.linspace(lo, hi, N_SW)
    sndr_list = []
    for v in vals:
        sp            = [{}, {}, {}]
        sp[stage_i]   = {kw_key: {param_key: v}}
        dout = pipe_fn(vin_pipe_tone, sp).astype(float)
        _, ps = compute_psd(dout)
        sndr_list.append(sndr_from_psd(ps))
    return vals, np.array(sndr_list)


fig4d,  ax4d  = plt.subplots(2, 3, figsize=(16, 9))
fig4e,  ax4e  = plt.subplots(2, 3, figsize=(16, 9))
fig4de, ax4de = plt.subplots(2, 3, figsize=(16, 9))
fig4d.suptitle('4d – SNDR vs Non-Ideality  (WITH Redundancy)', fontsize=13)
fig4e.suptitle('4e – SNDR vs Non-Ideality  (WITHOUT Redundancy)', fontsize=13)
fig4de.suptitle('4d/4e Comparison: With vs Without Redundancy', fontsize=13)

for idx, (xlabel, si, kw, pk, lo, hi) in enumerate(sweep_defs):
    v_r,  sndr_r  = _sweep_sndr(pipeline_redund,   si, kw, pk, lo, hi)
    v_nr, sndr_nr = _sweep_sndr(pipeline_noredund,  si, kw, pk, lo, hi)

    for ax_, v_, sn_, col in [(ax4d.flat[idx], v_r, sndr_r, 'steelblue'),
                               (ax4e.flat[idx], v_nr, sndr_nr, 'darkorange')]:
        ax_.plot(v_, sn_, color=col)
        ax_.set_xlabel(xlabel); ax_.set_ylabel('SNDR (dB)'); ax_.grid(True)

    ax4de.flat[idx].plot(v_r,  sndr_r,  color='steelblue',  label='With redundancy')
    ax4de.flat[idx].plot(v_nr, sndr_nr, color='darkorange', ls='--', label='No redundancy')
    ax4de.flat[idx].set_xlabel(xlabel); ax4de.flat[idx].set_ylabel('SNDR (dB)')
    ax4de.flat[idx].legend(fontsize=7); ax4de.flat[idx].grid(True)

fig4d.tight_layout();  fig4d.savefig('Q4d_sndr_sweep.png',   dpi=120); plt.show()
fig4e.tight_layout();  fig4e.savefig('Q4e_sndr_noredund.png', dpi=120); plt.show()
fig4de.tight_layout(); fig4de.savefig('Q4de_comparison.png',  dpi=120); plt.show()

print("Done – all figures saved.")
