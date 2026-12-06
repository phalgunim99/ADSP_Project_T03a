# FIR denoiser: MSE vs psycho-acoustic loss — complete results
## Variant 3a — speech in white noise

Every number below is measured on the same 30 held-out excerpts from six speakers that
appear nowhere in training. Generated from the stored result files; nothing is retyped.

---

## 0. Conclusions, up front

**1. The verification passes with an enormous margin.** Gradient descent on MSE reproduces the
closed-form Wiener filter to within **1.6e-07 dB** of held-out MSE,
against a pass threshold of 0.1 dB. This is a test of the implementation, not a finding:
MSE is a convex quadratic in the tap vector, so the optimiser has exactly one place to go.

**2. The psycho-acoustic loss as provided cannot be used as a training objective.** Its exact
minimiser is near-silence. Muting the signal entirely scores better than any real filter,
because the loss measures how audible the *error* is relative to the threshold the clean
signal sets — and a broadband signal masks itself to within about −2.7 dB, so deleting the
speech costs almost nothing while leaking noise into a spectral valley costs 10³–10⁴ per bin.
This is structural. Level calibration and threshold flooring were both tested and ruled out.

**3. Compared fairly, the two filters are equivalent.** At equal speech distortion the
masking-weighted filter shapes its residual sensibly — more gain at 2–3.5 kHz, less above
6 kHz, flattening the Wiener filter's audibility peak near 7 kHz — and wins on the
psycho-acoustic loss at 5 and 10 dB by a small but statistically solid margin (and loses
marginally at 0 dB). But PESQ and STOI, which neither
filter was fitted to, put the difference far below their just-noticeable thresholds. The effect
is real, reproducible, well-shaped, and most likely inaudible.

**4. There is a one-line reason the margin is small.** For an unconstrained per-frequency
filter, any frequency weighting cancels from both the distortion and the noise term, so it
cannot change the ideal gain at all. What survives is the *time variation* of the masking
threshold, which a time-invariant FIR cannot track.

**5. The loss's blind spot for attenuation shows up three independent times** — in the
degenerate training optimum, in the fixed-vs-adapted ablation at 10 dB, and under noise
mismatch, where it rates a filter that is worse than doing nothing as 2–6× better than the
correct one. PESQ shares the blind spot; STOI does not.

---

## 1. Setup

| | Train | Held out |
| --- | --- | --- |
| Speakers | p264, p247, p263, p283 | p360, p347, p334, p314, p339, p310 |
| Excerpts | 48 (12 per speaker) | 30 (5 per speaker) |
| Length | 2 s @ 16 kHz | 2 s @ 16 kHz |
| SNRs | 0, 5, 10 dB | 0, 5, 10 dB |

The split is **speaker-disjoint**: no voice appears in both halves. 30 × 3 held-out conditions,
above the required 20 × 3. Silence trimmed before cutting; every excerpt levelled to −26 dBFS
RMS on the int16 scale; every noise realisation drawn from a seed derived from
(split, SNR, excerpt index). Realised SNRs are exact to three decimals.

**Two choices that matter.** The masking model places the threshold in quiet at
`10**((LTQ-60)/20)` in the magnitude domain of a `normalized=True` STFT, i.e. it assumes
int16-scale samples — so signals are kept on that scale, not peak-normalised to ±1. At
−26 dBFS the signal-dependent masking term exceeds the quiet threshold in **98.8 %** of Bark
bins, so the threshold really is signal-adaptive. And with `d = L//2`, the filter output is
`out[n] = Σₖ h[k]·y[n+d−k]` compared against `clean[n]` — the centre-tap delay the Ch. 12
notebook introduces by hand.

Metrics: **MSE** absolute in dB on the int16 scale; **NMSE** residual power relative to the
clean signal; **SI-SDR**; **psycho-acoustic loss** = `percloss` from the provided module.
Because `percloss` varies by orders of magnitude across excerpts, both mean and median are
reported — the mean is dominated by a few hard excerpts.

---

## 2. Verification (the graded criterion)

**Criterion:** gradient-trained MSE filter vs closed-form Wiener, held-out MSE within 0.1 dB.

| L | SNR | Wiener MSE (dB) | GD-MSE MSE (dB) | difference | max abs tap diff | verdict |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | 0 | 57.8351 | 57.8351 | -1.28e-07 dB | 8.4e-08 | **PASS** |
| 16 | 5 | 55.0427 | 55.0427 | +1.37e-07 dB | 1.3e-07 | **PASS** |
| 16 | 10 | 51.9541 | 51.9541 | +1.33e-07 dB | 1.7e-07 | **PASS** |
| 32 | 0 | 57.8444 | 57.8444 | -1.28e-07 dB | 8.0e-08 | **PASS** |
| 32 | 5 | 55.0838 | 55.0838 | +4.55e-08 dB | 7.4e-09 | **PASS** |
| 32 | 10 | 51.9871 | 51.9871 | -1.67e-08 dB | 1.7e-08 | **PASS** |
| 64 | 0 | 57.8279 | 57.8279 | -1.16e-07 dB | 7.7e-08 | **PASS** |
| 64 | 5 | 55.0744 | 55.0744 | +1.56e-07 dB | 1.2e-07 | **PASS** |
| 64 | 10 | 51.9864 | 51.9864 | +1.29e-07 dB | 1.4e-07 | **PASS** |

Worst case is seven orders of magnitude inside the threshold. Expected, and worth stating as
such: both objectives are convex quadratics in `h`, so each has exactly one stationary point.
That fact is also what makes the rest of this report possible — every gradient run can be
checked against a closed-form optimum instead of being trusted.

---

## 3. Implementation cross-checks

| Check | Result |
| --- | --- |
| Cached masking threshold vs provided `percloss` | relative difference `0.0e+00` — bit-exact |
| Wiener normal equations vs Wiener–Hopf (L=32, 5 dB) | `max|Δh| = 4.7e-05`, relative `1.5e-04` |
| STFT-domain solve at W=1, μ=1 vs time-domain Wiener | train distortion −11.22 vs −11.17 dB |
| Realised SNRs | 0.000 / 5.000 / 10.000 dB |
| Median `|X|/mT` on held-out speech | **−2.68 dB** |

The last line is the single most important number in the project; section 4 explains why.
The Wiener–Hopf agreement confirms the correlation estimates are long enough — the residual
difference is the edge effect in the finite-sample correlations.

---

## 4. The provided loss is degenerate as a training objective

Scoring outputs that need no optimiser at all, on the full held-out set at 5 dB, L = 32:

| output | psycho-acoustic loss (mean) | median | held-out NMSE |
| --- | --- | --- | --- |
| noisy input (no filter) | 16575.0 | 11812.1 | -5.00 dB |
| Wiener, closed form (normal equations) | 716.7 | 501.5 | -9.23 dB |
| psycho-acoustic loss as provided (μ=1) | 1.2 | 1.2 | -0.35 dB |
| mute (h = 0) | 1.2 | 1.2 | 0.00 dB ⟵ |

Muting beats passing the noisy signal by a factor of
**13889×**, and the exact
closed-form minimiser of the loss lands essentially on top of muting.

**Why, mechanically.** `mT` is the threshold *produced by the clean signal*, and a broadband
signal largely masks itself: the median of `|X|/mT` is only −2.68 dB. So an error as large as
the entire signal reads as "just at threshold" and costs ≈1 per bin, while noise sitting in a
spectral valley is 30–40 dB above threshold and costs 10³–10⁴ per bin. The loss is a
**noise-audibility** measure with no meaningful signal-preservation term.

**Two alternative explanations, both tested and rejected:**

- *Level calibration.* Masking dominates the quiet threshold in 98.8 % of Bark bins, and in
  that regime the loss is scale-invariant. Shifting playback level by ±20 dB changes nothing.
- *Unbounded weights in quiet bins.* Flooring the threshold at `max(mT, 10^(−D/20)·rms|X|)`
  does not rescue it: even at a brutal D = 20 dB the optimum still heavily attenuates. The
  asymmetry is present in **every** bin, not only quiet ones.

This does not make `percloss` a bad measure. It is sound for what the demo page uses it for —
ranking two candidates that both preserve the signal. It is not usable as a standalone
objective for a system that is free to attenuate.

### Diagnostic output

```
=== what does the psychoacoustic loss think of trivial outputs? (held-out, 5 dB) ===
  output = clean                 :       0.0000
  output = noisy (passthrough)   :    8178.4281
  output = all zeros (mute)      :       1.1547
  output = 0.500 * noisy          :    2044.7253
  output = 0.500 * clean          :       0.2887
  output = 0.100 * noisy          :      82.6582
  output = 0.100 * clean          :       0.9353
  output = 0.010 * noisy          :       1.9428
  output = 0.010 * clean          :       1.1317
  output = 0.001 * noisy          :       1.1599
  output = 0.001 * clean          :       1.1524

=== where does the loss mass sit? (one excerpt, noisy input, 5 dB) ===
  top   0.1% of bins carry  17.4% of the loss
  top   1.0% of bins carry  53.2% of the loss
  top  10.0% of bins carry  92.9% of the loss
  mT: min 1.88  1%ile 2.78  median 100  max 5.7e+03
  |C|/mT  in dB: median -2.7  95%ile 6.2
  loss-weighted mean frequency: 5176 Hz;  top bin 3891 Hz
  frame loss vs frame clean energy: corr = -0.186 (negative => silence dominates)

=== conditioning of the psycho-acoustic normal equations (L=32, 8 excerpts) ===
  eigenvalue spread: 6.6e+06 .. 1.12e+10   condition number 1.7e+03
  MSE problem condition number    44
```

### Threshold-floor sweep

```
method             NMSE dB  SI-SDR dB    percloss   sum(h)   ||h||
Wiener / MSE        -9.204      8.610      482.43    0.973   0.412
psy  D=20 dB        -2.155      3.717        6.64    0.415   0.083
psy  D=30 dB        -1.027      2.740        1.47    0.217   0.040
psy  D=40 dB        -0.629      2.795        1.15    0.132   0.025
psy  D=50 dB        -0.470      3.290        1.13    0.095   0.018
psy  D=60 dB        -0.415      3.523        1.13    0.082   0.016
psy  D=inf dB       -0.412      3.540        1.13    0.081   0.016
mute (h=0)           0.000      0.000        1.14    0.000   0.000
passthrough         -5.000      4.998    11543.56    1.000   1.000
```

---

## 5. Why a perceptual weighting can barely change the filter

Minimise, over an **unconstrained** per-frequency `H(f)`:

```
J = Σ_f W(f) · [ μ·|1−H(f)|²·S_xx(f)  +  |H(f)|²·S_nn(f) ]
```
Differentiating and setting to zero gives

```
H(f) = μ·S_xx(f) / ( μ·S_xx(f) + S_nn(f) )
```
**`W(f)` cancels.** Both terms at frequency `f` carry the same weight, so any frequency
weighting — psycho-acoustic or otherwise — leaves the ideal gain untouched. A perceptual
weighting cannot, by itself, tell you to denoise differently; it can only change *where on the
distortion/noise curve* you sit, which is what μ does.

Two second-order effects survive: the **FIR length constraint** (with L taps `H` cannot equal
the ideal gain, and the weighting decides where the approximation error goes) and the **time
variation of `mT`** (the weight changes frame to frame; a time-invariant FIR cannot follow it,
so the weighting effectively re-weights frames).

**A testable prediction separates them:** if the length constraint dominated, the gap between
the two filters would shrink as L grows. It does not — fitted at L = 8 … 256 the relative
difference stays flat. So the time variation is the driver, which the ablation in section 9
confirms independently.

```
L        mu*   |dh|/|h|   |dH|/|H|  max |dH| dB
    8   5.11e+03     0.2819     0.2617         7.97
   16   4.13e+03     0.2320     0.2309         7.67
   32   4.01e+03     0.2358     0.2347         7.89
   64   4.06e+03     0.2493     0.2479         7.45
  128      4e+03     0.2543     0.2542         7.92
  256   3.92e+03     0.2706     0.2702         9.89
```

---

## 6. Making the comparison fair, and the main result

Comparing a Wiener filter against a filter that outputs silence says nothing. So the error at
the filter output is split into its two physical parts:

```
error = x − h*(x+n) = (x − h*x) − (h*n)
                       distortion     residual noise
```
and each is weighted by the same masking threshold, with an explicit trade-off:

```
J(W, μ) = μ · Σ W·|X − HX|²  +  Σ W·|HN|²
```
`W=1, μ=1` is the Wiener filter. `W=1/mT², μ=1` is `percloss` exactly (the cross-term vanishes
because speech and noise are uncorrelated) — the degenerate case. μ is the only addition, and
it is the standard speech-distortion-weighted formulation, not an invention.

**μ is then fixed so the masking-weighted filter has exactly the Wiener filter's speech
distortion on the training set**, so any remaining difference is purely how the residual is
shaped. Fitted values:

| L | μ* at 0 dB | 5 dB | 10 dB |
| --- | --- | --- | --- |
| 16 | 4.54e+03 | 4.81e+03 | 5.01e+03 |
| 32 | 4.93e+03 | 4.78e+03 | 5e+03 |
| 64 | 4.75e+03 | 4.77e+03 | 4.98e+03 |

That μ* ≈ 5000 is itself a result: it measures how strongly the raw loss is biased against
keeping the signal.

### Full held-out results, L = 32


**0 dB SNR** (30 excerpts, 6 unseen speakers)

| method | MSE dB | NMSE dB | SI-SDR dB | psy loss (mean) | (median) | distortion dB | residual noise dB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| noisy input (no filter) | 64.31 | 0.00 | 0.00 | 52673.9 | 36134.8 | -300.00 | 0.00 |
| Wiener, closed form (normal equations) | 57.84 | -6.46 | 5.29 | 392.6 | 250.6 | -9.23 | -10.15 |
| Wiener, closed form (Wiener–Hopf) | 57.84 | -6.46 | 5.29 | 392.8 | 250.7 | -9.23 | -10.15 |
| gradient descent on MSE | 57.84 | -6.46 | 5.29 | 392.6 | 250.6 | -9.23 | -10.15 |
| masking-weighted, matched distortion | 57.89 | -6.42 | 5.27 | 405.0 | 235.5 | -9.31 | -9.95 |
| gradient descent, matched distortion | 57.89 | -6.42 | 5.27 | 405.0 | 235.5 | -9.31 | -9.95 |
| ablation: masking off (quiet threshold only) | 57.93 | -6.38 | 5.21 | 373.9 | 239.4 | -9.21 | -10.01 |
| psycho-acoustic loss as provided (μ=1) | 64.19 | -0.12 | 1.32 | 1.2 | 1.2 | -0.12 | -45.33 |
| gradient descent on the provided loss | 61.93 | -2.38 | 1.58 | 2.3 | 2.1 | -2.46 | -19.45 |
| ablation: fixed Wiener (all SNRs pooled) | 57.86 | -6.45 | 5.41 | 1250.0 | 811.2 | -11.06 | -8.60 |
| ablation: fixed masking-weighted | 57.89 | -6.42 | 5.40 | 1189.1 | 701.9 | -11.24 | -8.44 |
| mute (h = 0) | 64.31 | 0.00 | 0.00 | 1.2 | 1.2 | 0.00 | -300.00 |

**5 dB SNR** (30 excerpts, 6 unseen speakers)

| method | MSE dB | NMSE dB | SI-SDR dB | psy loss (mean) | (median) | distortion dB | residual noise dB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| noisy input (no filter) | 59.31 | -5.00 | 5.00 | 16575.0 | 11812.1 | -300.00 | -5.00 |
| Wiener, closed form (normal equations) | 55.08 | -9.23 | 8.70 | 716.7 | 501.5 | -12.20 | -12.72 |
| Wiener, closed form (Wiener–Hopf) | 55.08 | -9.23 | 8.70 | 716.9 | 501.6 | -12.20 | -12.72 |
| gradient descent on MSE | 55.08 | -9.23 | 8.70 | 716.7 | 501.5 | -12.20 | -12.72 |
| masking-weighted, matched distortion | 55.03 | -9.28 | 8.79 | 649.9 | 405.6 | -12.45 | -12.56 |
| gradient descent, matched distortion | 55.03 | -9.28 | 8.79 | 649.9 | 405.6 | -12.45 | -12.56 |
| ablation: masking off (quiet threshold only) | 55.13 | -9.18 | 8.65 | 714.1 | 500.0 | -12.17 | -12.65 |
| psycho-acoustic loss as provided (μ=1) | 63.96 | -0.35 | 2.22 | 1.2 | 1.2 | -0.35 | -40.77 |
| gradient descent on the provided loss | 61.92 | -2.39 | 2.49 | 1.5 | 1.4 | -2.42 | -24.62 |
| ablation: fixed Wiener (all SNRs pooled) | 55.36 | -8.95 | 8.42 | 396.5 | 273.2 | -11.06 | -13.62 |
| ablation: fixed masking-weighted | 55.31 | -9.00 | 8.51 | 378.1 | 231.0 | -11.24 | -13.46 |
| mute (h = 0) | 64.31 | 0.00 | 0.00 | 1.2 | 1.2 | 0.00 | -300.00 |

**10 dB SNR** (30 excerpts, 6 unseen speakers)

| method | MSE dB | NMSE dB | SI-SDR dB | psy loss (mean) | (median) | distortion dB | residual noise dB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| noisy input (no filter) | 54.31 | -10.00 | 10.00 | 5223.9 | 3665.1 | -300.00 | -10.00 |
| Wiener, closed form (normal equations) | 51.99 | -12.32 | 12.10 | 959.6 | 658.0 | -16.46 | -14.84 |
| Wiener, closed form (Wiener–Hopf) | 51.99 | -12.32 | 12.10 | 959.9 | 658.1 | -16.46 | -14.84 |
| gradient descent on MSE | 51.99 | -12.32 | 12.10 | 959.6 | 658.0 | -16.46 | -14.84 |
| masking-weighted, matched distortion | 51.84 | -12.46 | 12.27 | 862.7 | 557.6 | -17.13 | -14.66 |
| gradient descent, matched distortion | 51.84 | -12.46 | 12.27 | 862.7 | 557.6 | -17.13 | -14.66 |
| ablation: masking off (quiet threshold only) | 52.04 | -12.27 | 12.06 | 969.7 | 665.5 | -16.39 | -14.80 |
| psycho-acoustic loss as provided (μ=1) | 63.34 | -0.97 | 2.55 | 1.2 | 1.1 | -0.97 | -37.10 |
| gradient descent on the provided loss | 62.05 | -2.26 | 2.76 | 1.2 | 1.2 | -2.27 | -30.11 |
| ablation: fixed Wiener (all SNRs pooled) | 54.07 | -10.24 | 10.13 | 124.9 | 81.7 | -11.06 | -18.60 |
| ablation: fixed masking-weighted | 53.95 | -10.36 | 10.30 | 118.6 | 70.6 | -11.24 | -18.45 |
| mute (h = 0) | 64.31 | 0.00 | 0.00 | 1.2 | 1.2 | 0.00 | -300.00 |

Reading it: **gradient descent lands exactly on the closed forms** for both convex objectives
(`gd_mse` = `wiener_ne`, `gd_psy_matched` = `psy_matched` to two decimals). Only the degenerate
μ=1 run fails to fully converge in 4000 steps — it is still travelling towards mute, which is a
conditioning problem (condition number 1.7e3 against 44 for MSE), not a modelling one.

**At matched distortion the two filters are within a fifth of a dB on the waveform metrics.**
The masking-weighted filter is better on MSE and SI-SDR at 10 dB, marginally worse at 0 dB.

**On the perceptual metric it wins at 5 and 10 dB and loses slightly at 0 dB:**

| SNR | Wiener psy loss | masking-weighted | change |
| --- | --- | --- | --- |
| 0 dB | 392.6 | 405.0 | +3.1 % |
| 5 dB | 716.7 | 649.9 | -9.3 % |
| 10 dB | 959.6 | 862.7 | -10.1 % |

### How the filters differ in shape

At equal distortion, 5 dB, L = 32, the masking-weighted filter keeps about **4 dB more gain
between 2 and 3.5 kHz** and about **4 dB less above 6 kHz**, and tracks the ideal gain
`S_xx/(S_xx+S_nn)` more smoothly — the Wiener filter ripples more because it fits that curve
under an unweighted error.

In the residual, expressed as noise-to-mask ratio (0 dB = just audible), the Wiener filter
leaves a peak of about **20 dB near 7 kHz**, where speech has almost no energy so the threshold
is low and surviving noise is plainly audible. The masking-weighted filter flattens that to
about **15 dB**, paying roughly 4 dB more at 1–3 kHz where the speech masks it. It does not
denoise *more*; it moves the audible part of the residual to where the ear is less likely to
catch it. See `fig1_responses.png` and `fig5_residual_vs_threshold.png`.

---

## 7. The trade-off curve (the cleanest form of the comparison)

One operating point can mislead, so both weightings were swept over μ from 1e−2 to 1e10 and
interpolated onto a common speech-distortion grid. Noise audibility of the masking-weighted
family minus the MSE family, at equal distortion:

| SNR | median gap | best case | worst case |
| --- | --- | --- | --- |
| 0 dB | **-0.86 dB** | -5.32 dB | -0.25 dB |
| 5 dB | **-0.87 dB** | -4.50 dB | -0.25 dB |
| 10 dB | **-0.86 dB** | -3.32 dB | -0.26 dB |

The masking-weighted family sits **about 0.86 dB lower in noise audibility at equal
distortion**, up to 5.3 dB lower in the aggressive-denoising region, and **never worse at any
operating point** — the same figure at all three SNRs. The advantage is real and consistent;
it is simply small near the Wiener operating point and grows as you denoise harder.
See `fig3_tradeoff.png`. Both families share their end points: μ→0 gives mute, μ→∞ gives
pass-through.

---

## 8. Filter-length sweep

**Length does not matter for this task.** Wiener filter, held out:

| L | 0 dB | 5 dB | 10 dB |
| --- | --- | --- | --- |
| 16 | 57.84 / 5.33 / 401 | 55.04 / 8.75 / 721 | 51.95 / 12.14 / 964 |
| 32 | 57.84 / 5.29 / 393 | 55.08 / 8.70 / 717 | 51.99 / 12.10 / 960 |
| 64 | 57.83 / 5.32 / 393 | 55.07 / 8.71 / 717 | 51.99 / 12.10 / 958 |

(MSE dB / SI-SDR dB / psycho-acoustic loss.)

Sixteen taps already resolve the only distinction available — low-frequency speech against
flat noise — and the remaining 48 taps buy nothing. The masking-weighted advantage is equally
flat in L:

| L | 0 dB | 5 dB | 10 dB |
| --- | --- | --- | --- |
| 16 | +8.0 % | +9.1 % | +10.3 % |
| 32 | -3.1 % | +9.3 % | +10.1 % |
| 64 | +3.0 % | +9.6 % | +10.3 % |

(Reduction in psycho-acoustic loss vs Wiener; positive = masking-weighted better.)

This is the same evidence as section 5 from the other direction: if the perceptual weighting
were mainly re-allocating scarce taps, the gap would close as taps became plentiful.

---

## 9. Ablations

### 9a. Fixed vs signal-adapted filter

One filter fitted across all three SNRs, against one per SNR (L = 32, held out):

| | 0 dB | 5 dB | 10 dB |
| --- | --- | --- | --- |
| adapted, MSE dB | 57.84 | 55.08 | 51.99 |
| fixed, MSE dB | 57.86 | 55.36 | 54.07 |
| adapted, SI-SDR dB | 5.29 | 8.70 | 12.10 |
| fixed, SI-SDR dB | 5.41 | 8.42 | 10.13 |
| adapted, psy loss | 393 | 717 | 960 |
| fixed, psy loss | 1250 | 396 | 125 |

The adapted filter wins on MSE everywhere, and the penalty for a single fixed filter grows
with SNR — negligible at 0 dB, about 2 dB of MSE and 2 dB of SI-SDR at 10 dB. Expected
asymmetry: a pooled filter is tuned near the middle SNR, and over-attenuating a clean signal
costs more than under-attenuating a dirty one.

**But the psycho-acoustic loss column disagrees with both other metrics.** At 10 dB the fixed
filter scores 125 against the adapted filter's
960 — about
8× better — while being
2 dB worse on MSE *and* 2 dB worse on SI-SDR. The fixed filter over-attenuates at 10 dB, and
this loss rewards attenuation. That is the second independent demonstration of the bias.

### 9b. Masking component switched off

Replacing the signal-adaptive threshold with the fixed threshold in quiet — a time-invariant
perceptual weighting curve — and matching distortion the same way:

| L | μ* (adaptive) | μ* (quiet threshold only) |
| --- | --- | --- |
| 16 | 4.81e+03 | 0.992 |
| 32 | 4.78e+03 | 0.975 |
| 64 | 4.77e+03 | 0.975 |

| SNR | Wiener | masking-weighted | masking **off** |
| --- | --- | --- | --- |
| 0 dB | 393 | 405 | 374 |
| 5 dB | 717 | 650 | 714 |
| 10 dB | 960 | 863 | 970 |

Two things. The required **μ\* collapses from ~5000 to ~1** — a filter under a fixed frequency
weighting needs essentially no distortion correction, exactly as the cancellation argument in
section 5 predicts, since a time-invariant `W(f)` leaves the ideal gain unchanged. And the
resulting filter performs almost identically to Wiener, with mixed sign and no consistent gain.

**So the entire (small) perceptual advantage comes from the signal-adaptive, time-varying part
of the masking model.** A static perceptual weighting curve buys nothing.

---

## 10. Independent metrics: PESQ and STOI

The section-6 result is circular as it stands — the masking-weighted filter was fitted to
minimise `percloss`, so winning on `percloss` is partly guaranteed. PESQ (quality, 1–4.5) and
STOI (intelligibility, 0–1) were optimised against by neither filter.

| L = 32 | 0 dB | 5 dB | 10 dB |
| --- | --- | --- | --- |
| noisy input | 1.039 / 0.654 | 1.058 / 0.723 | 1.105 / 0.780 |
| Wiener | 1.123 / 0.653 | 1.138 / 0.721 | 1.186 / 0.779 |
| masking-weighted, matched | 1.110 / 0.653 | 1.138 / 0.722 | 1.190 / 0.779 |
| loss as provided (near-mute) | 1.190 / 0.638 | 1.300 / 0.703 | 1.430 / 0.759 |

(PESQ / STOI, higher better on both.)

### Paired tests, masking-weighted minus Wiener (n = 30 per cell)

| SNR | psycho-acoustic loss | PESQ | STOI |
| --- | --- | --- | --- |
| 0 dB | +12.4, p=9e-01, 19/30 | -0.0128, p=4e-09, 1/30 | +0.0003, p=2e-01, 17/30 |
| 5 dB | -66.8, p=3e-07, 28/30 | -0.0002, p=3e-01, 19/30 | +0.0008, p=2e-04, 24/30 |
| 10 dB | -97.0, p=9e-09, 29/30 | +0.0041, p=9e-04, 25/30 | +0.0005, p=3e-04, 24/30 |

The `percloss` advantage is real and strongly significant at 5 and 10 dB — winning on 28 and 29
of 30 excerpts. At 0 dB it is not significant at all (p = 0.92), so the matched-distortion
point there is genuinely not an improvement, and the "never worse" statement in section 7
holds for the interpolated curve, not for that operating point.

**On the independent metrics the effect essentially vanishes.** PESQ differences of −0.013 to
+0.004 on a scale running to 4.5, against a just-noticeable difference usually quoted near
0.1–0.2; STOI differences below 0.001. Several are statistically significant — with n = 30 a
paired test detects tiny consistent effects easily — but **statistical significance is not
perceptual significance**, and at 0 dB PESQ actually prefers the Wiener filter on 29 of 30
excerpts.

So the honest verdict is weaker than section 6 alone suggests: **the two filters are
perceptually equivalent as far as any metric outside the training objective can tell.**

### Two further things these metrics expose

**STOI catches the degeneracy; PESQ is fooled by it.** STOI ranks the near-mute filter worst at
every SNR, which is correct — you cannot understand silence. PESQ ranks it **best** at every
SNR, scoring it 1.43 against the Wiener filter's
1.19 at 10 dB. So `percloss` is not uniquely blind to
attenuation; a widely used ITU standard shares the flaw, and only the intelligibility measure
resists it.

**Neither filter improves intelligibility at all.** STOI for the Wiener output is
0.653 against 0.654
for the untouched noisy signal at 0 dB — flat or marginally negative at every SNR, while
SI-SDR improves by 2–5 dB. That is the well-known result that single-channel noise reduction
raises quality without raising intelligibility, reproduced cleanly. It also sets the scale:
PESQ never exceeds 1.43 on a 4.5 range for any filter here. A 32-tap time-invariant FIR is a
weak speech enhancer, and the gap from either filter to clean speech dwarfs the gap between
the two filters.

---

## 11. Extension: generalisation to unseen noise

Both filters fitted on **white** noise, then tested on three noise types neither had seen:
**babble** (speech-shaped), **typing** (impulsive), **air conditioner** (low-frequency). For
each type a Wiener filter was also refitted on that noise, giving the ceiling. Same 30 held-out
excerpts, L = 32.


### SI-SDR (dB)

| filter | Babble 0/5/10 | Typing 0/5/10 | AirCon 0/5/10 |
| --- | --- | --- | --- |
| noisy (no filter) | -0.01 / 5.00 / 10.00 | 0.02 / 4.99 / 10.00 | 0.02 / 4.99 / 10.00 |
| Wiener, white-trained | -0.89 / 3.86 / 9.02 | 0.00 / 4.60 / 9.54 | -2.02 / 3.29 / 8.61 |
| masking, white-trained | -0.76 / 3.98 / 9.20 | -0.33 / 4.50 / 9.57 | -2.48 / 3.18 / 8.69 |
| Wiener, refitted (ceiling) | 0.01 / 4.89 / 9.96 | 1.56 / 5.93 / 10.35 | 2.74 / 6.40 / 10.55 |

### psycho-acoustic loss

| filter | Babble 0/5/10 | Typing 0/5/10 | AirCon 0/5/10 |
| --- | --- | --- | --- |
| noisy (no filter) | 5831 / 1115 / 403 | 9759 / 3968 / 1007 | 787 / 164 / 90 |
| Wiener, white-trained | 473 / 209 / 158 | 180 / 253 / 244 | 80 / 44 / 36 |
| masking, white-trained | 460 / 231 / 165 | 207 / 282 / 259 | 85 / 47 / 40 |
| Wiener, refitted (ceiling) | 1086 / 462 / 284 | 930 / 1274 / 600 | 471 / 135 / 85 |

### PESQ

| filter | Babble 0/5/10 | Typing 0/5/10 | AirCon 0/5/10 |
| --- | --- | --- | --- |
| noisy (no filter) | 1.103 / 1.161 / 1.365 | 1.074 / 1.130 / 1.253 | 1.088 / 1.196 / 1.379 |
| Wiener, white-trained | 1.180 / 1.246 / 1.420 | 1.135 / 1.181 / 1.319 | 1.120 / 1.275 / 1.421 |
| masking, white-trained | 1.163 / 1.234 / 1.410 | 1.126 / 1.176 / 1.318 | 1.103 / 1.263 / 1.414 |
| Wiener, refitted (ceiling) | 1.086 / 1.157 / 1.336 | 1.139 / 1.167 / 1.296 | 1.159 / 1.247 / 1.419 |

### STOI

| filter | Babble 0/5/10 | Typing 0/5/10 | AirCon 0/5/10 |
| --- | --- | --- | --- |
| noisy (no filter) | 0.619 / 0.721 / 0.773 | 0.657 / 0.731 / 0.795 | 0.720 / 0.776 / 0.820 |
| Wiener, white-trained | 0.617 / 0.719 / 0.773 | 0.656 / 0.729 / 0.794 | 0.716 / 0.774 / 0.819 |
| masking, white-trained | 0.618 / 0.720 / 0.773 | 0.656 / 0.730 / 0.795 | 0.717 / 0.775 / 0.820 |
| Wiener, refitted (ceiling) | 0.619 / 0.720 / 0.773 | 0.655 / 0.731 / 0.796 | 0.719 / 0.776 / 0.820 |

**A white-trained filter is not merely suboptimal off-distribution — it can be actively
harmful.** On air-conditioner noise at 0 dB it takes SI-SDR from 0.02 dB
(doing nothing) down to **-2.02 dB**. The reason is structural: the filter is a
low-pass, because that is what white noise calls for, and air-conditioner noise is concentrated
at exactly the low frequencies it passes. Refitting recovers
+2.74 dB, so the information is there — the filter is pointed the wrong way.

**Neither loss generalises better.** Paired over the 30 excerpts, masking-weighted minus Wiener
stays within ±0.5 dB SI-SDR at every noise type and SNR, with mixed sign. Same verdict as the
matched case, now under distribution shift: **equivalent**. A prediction made earlier in the
project — that the gap would *widen* on speech-shaped noise — was **not** confirmed; it stayed
at 0.1–0.2 dB.

### The loss inverts the ranking

| psycho-acoustic loss, 0 dB | Babble | Typing | AirCon |
| --- | --- | --- | --- |
| white-trained (**mismatched**) | **473** | **180** | **80** |
| refitted (correct filter) | 1086 | 930 | 471 |
| …but SI-SDR prefers the refitted one by | 0.9 dB | 1.6 dB | 4.8 dB |

At every noise type and every SNR the **mismatched** filter scores 2–6× *better* on `percloss`
than the correctly refitted one — including the air-conditioner case where the mismatched
filter is worse than applying no filter at all. Anyone selecting a filter by this loss would
deploy the broken one, with the margin looking decisive. Third independent demonstration of the
same bias. PESQ partially inverts here too; STOI is flat and does not mislead.

### Babble, as predicted

The prediction that a fixed spectral tilt would have little to exploit against speech-shaped
noise holds clearly: on babble at 0 dB even the **refitted** Wiener filter manages 0.01 dB
SI-SDR — no better than leaving the signal alone — against +5.29 dB for white noise at the
same input SNR. When the noise spectrum matches the speech spectrum there is nothing for a
time-invariant filter to separate.

**Method caveat:** the masking-weighted "oracle" is not a clean ceiling, because its μ is
matched to the refitted Wiener filter's distortion and that operating point moves with noise
type (μ* ranges from 496 to 4282).
The refitted **Wiener** filter is the honest reference ceiling, and is what the tables report.

---

## 12. What the assignment asked

**How do the two filters differ?** Both are low-pass. At equal speech distortion the
masking-weighted filter keeps ~4 dB more gain at 2–3.5 kHz and ~4 dB less above 6 kHz, and
tracks the ideal Wiener gain more smoothly. In the residual it flattens the noise-to-mask
ratio: the Wiener filter's 20 dB audibility peak near 7 kHz drops to about 15 dB, paid for
with ~4 dB more audibility at 1–3 kHz where the speech masks it.

**Which is better, by which measure?**

| Measure | Winner | Margin |
| --- | --- | --- |
| Held-out MSE | tie | within 0.15 dB either way |
| SI-SDR | tie | within 0.17 dB either way |
| Psycho-acoustic loss, equal distortion | masking-weighted | 0.86 dB median; p < 1e−6 at 5 and 10 dB, n.s. at 0 dB |
| PESQ | tie | ≤ 0.013, far below JND |
| STOI | tie | ≤ 0.001 |
| Psycho-acoustic loss, unconstrained | the mute filter | degenerate — see section 4 |
| Generalisation to unseen noise | tie | within ±0.5 dB, mixed sign |

**One sentence:** a perceptual weighting cannot change what the optimal denoiser does, only
where on the distortion/noise curve you choose to sit — because for an unconstrained
per-frequency filter the weight cancels from both terms — and what survives is the time
variation of the masking threshold, worth about 0.9 dB of noise audibility and nothing a
listener-independent metric can detect.

**The result that was not asked for, and matters more:** `percloss` is a one-sided
noise-audibility measure. It is a good comparator between candidates that both preserve the
signal — which is what its demo page uses it for — and it is not a usable training objective or
selection criterion for a system free to attenuate. Three independent demonstrations in this
report; PESQ shares the flaw; STOI does not.

---

## 13. Limitations

- **No listening test.** Every perceptual claim here is from a model of hearing, not from ears.
  The 0.86 dB is a number, not a reported audible difference.
- **One corpus, one bandwidth, one noise type for training.** The degeneracy and the
  cancellation argument are structural and would reproduce anywhere; the specific figures
  (0.86 dB, ~4 dB response difference, μ* ≈ 5000) would move with different speech.
- **16 kHz.** The most interesting effect sits at 6–8 kHz. At telephone bandwidth it would be
  invisible; at 48 kHz there would be more room above 6 kHz and possibly a larger effect.
- **μ-matching is a choice.** Matching on *training* distortion is why 0 dB generalises least
  well. Matching on held-out distortion, or on noise reduction instead, would move that cell.
- **The μ formulation is an addition to the provided loss**, not part of it. μ=1 recovers
  `percloss` exactly; everything else is a deliberate modification, flagged as such throughout.
- **`gd_psy_mu1` did not fully converge** in 4000 steps (still ~1–2 dB of MSE from its own
  closed-form optimum, travelling towards mute). Reported rather than hidden; the closed form
  is what the conclusions rest on.

---

## 14. Files and reproduction

| File | Purpose |
| --- | --- |
| `common.py` | STFT matching `percloss` exactly, cached-threshold loss, FIR + alignment, metrics, mixing |
| `build_data.py` | Speaker-disjoint split, excerpts, levelling, seeded noise → `dataset_3a.npz` |
| `filters.py` | Wiener normal equations, Wiener–Hopf, gradient descent, closed form of the psy optimum |
| `run_all.py` | Full sweep: 3 lengths × 3 SNRs × all methods, μ matching, trade-off curves, ablations |
| `independent_metrics.py` | PESQ, STOI, paired Wilcoxon tests |
| `extension.py` | Unseen-noise generalisation |
| `make_plots.py`, `export_audio.py` | Figures and listening files |
| `verify_loss.py` | Cached loss vs provided `percloss`; threshold adaptivity |
| `t2_diagnose.py`, `t3_floor.py`, `t5a_cancel.py` | The three diagnostics behind sections 4 and 5 |
| `make_report.py` | Generates this document from the stored results |

Order: `build_data.py` → `verify_loss.py` → `run_all.py` → `make_plots.py` → `export_audio.py`
→ `independent_metrics.py` → `extension.py`. Full sweep ~70 min on CPU, almost all of it in the
two gradient-descent runs on the psycho-acoustic objective at L = 32; everything else is closed
form and takes seconds.

Setup: clone `TUIlmenauAMS/Python-Audio-Coder` and put `psyacloss_torch.py` and
`PythonPsychoacoustics/psyacmodel_torch.py` on the path (`common.py` expects them in `psylib/`);
clone `microsoft/MS-SNSD` with `--filter=blob:none` and check out only the speakers needed.
Dependencies: `torch`, `scipy`, `soundfile`, `pesq`, `pystoi`.

**Two numbers to re-check first if anything looks wrong:** `percloss(clean, noisy)` at 5 dB
should be in the thousands, and the median of `|X|/mT` should be near −2.7 dB. If the second is
far below that, the amplitude scale is wrong and every conclusion about the threshold changes.

### Figures

| File | Shows |
| --- | --- |
| `fig1_responses.png` | Magnitude responses at L=32, all three SNRs, against the ideal gain |
| `fig2_responses_vs_L.png` | The same at L = 16/32/64 |
| `fig3_tradeoff.png` | Distortion vs noise audibility, both weighting families |
| `fig4_metrics_vs_L.png` | MSE, SI-SDR and psy loss against filter length |
| `fig5_residual_vs_threshold.png` | Residual spectrum vs masking threshold; noise-to-mask ratio |
| `fig6_impulse_and_gd.png` | Impulse responses and gradient-descent convergence |

<!-- generated by make_report.py from the stored result files -->
