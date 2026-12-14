# T03a — Does a psycho-acoustic loss give a better short FIR denoiser than MSE?

ADSP Seminar WS 2026/27, TU Ilmenau
Muhammad Awais · Jhalak Dave · Ziara Iqbal · Phalguni Mishra

Speech in white noise. One FIR denoiser of `L` taps, fitted three ways — closed-form
Wiener, gradient descent on MSE, gradient descent on the psycho-acoustic loss of the
TU Ilmenau `PsychoacousticLoss` repository — compared on held-out speech from speakers
none of them were fitted to.

---

## How to run

**In Colab, installing nothing:** open `FIR_psychoacoustic_3a_colab.ipynb` and choose
*Runtime -> Run all*. It clones both repositories, fetches exactly the speech files the
fixed split uses, rebuilds the dataset, and runs the whole study: the verification check,
the matched-distortion comparison, the figures, the audio examples and the PESQ/STOI
tests. `FAST = True` in cell 0 (the default) restricts the gradient runs to L = 32 and
takes roughly 15 min on a free CPU runtime; `FAST = False` runs the full
L in {16, 32, 64} sweep.

### Running locally

Complete sequence from nothing. **macOS or Linux**, in Terminal:

```bash
git clone https://gitlab.tu-ilmenau.de/phmi2765/ADSP_Project_T03a.git
cd ADSP_Project_T03a
python3 -m venv .venv
source .venv/bin/activate
pip install torch numpy scipy soundfile
python quick_run.py
```

**Windows**, in PowerShell:

```powershell
git clone https://gitlab.tu-ilmenau.de/phmi2765/ADSP_Project_T03a.git
cd ADSP_Project_T03a
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
pip install torch numpy scipy soundfile
python quick_run.py
```

The `Set-ExecutionPolicy` line applies to that PowerShell window only; Windows blocks the
virtual-environment activation script by default. Do not wrap the run in
`Measure-Command` -- it discards the script's output. `quick_run.py` prints its own
elapsed time.

The `pip install` step downloads about 1 GB, almost all of it PyTorch.

`quick_run.py` runs the verification check and the degeneracy headline, and nothing else:
about three minutes. It does not produce the figures, the audio examples or the
PESQ/STOI tests.

| | |
| --- | --- |
| Runtime, cold (nothing cached) | **189 s** |
| Hardware | Apple M4, macOS, **CPU only**, no GPU |
| numpy BLAS backend | Accelerate |

Reproduced independently on three machines across two architectures and two BLAS
libraries: identical held-out MSE figures to four decimal places, and PASS on every cell.

### The full study locally

This additionally produces the figures, the audio examples, the PESQ/STOI tests and the
unseen-noise extension. Install the extra dependencies into the same virtual environment,
then run the scripts in order:

```bash
pip install matplotlib pesq pystoi

python build_data.py
python verify_loss.py
python run_all.py                # ~70 min
python make_plots.py             # -> figures/
python export_audio.py           # -> audio/
python independent_metrics.py
python extension.py
python make_report.py            # -> FIR_psychoacoustic_3a_RESULTS.md
```

The same sequence runs unchanged on Windows once the virtual environment is active.
`extension.py` needs the MS-SNSD noise recordings; set `MSSNSD_DIR` to your checkout if
it is not in the repository folder.

The notebook and these scripts build the same dataset from the same seeds and solve for
the same filters; the shared definitions in the notebook are copies of those in
`common.py` and `build_data.py`.

**On Apple silicon the run prints `RuntimeWarning: divide by zero`, `overflow` and
`invalid value encountered in matmul`.** These come from numpy's Accelerate backend
rather than from this code; numpy's 2.3.0 release notes describe them as a known
Accelerate problem, harmless, with a fix promised by Apple. The verification check below
passes with six orders of magnitude of margin on the same run that prints them.

### Verification check

**Gradient-trained MSE filter vs closed-form Wiener, held-out MSE. Threshold: 0.1 dB.**

| L | SNR | Wiener (dB) | GD-MSE (dB) | difference | verdict |
| --- | --- | --- | --- | --- | --- |
| 32 | 0 dB | 57.8444 | 57.8444 | 1.28e-07 | **PASS** |
| 32 | 5 dB | 55.0838 | 55.0838 | 4.55e-08 | **PASS** |
| 32 | 10 dB | 51.9871 | 51.9871 | 1.67e-08 | **PASS** |

**Worst case 1.28e-07 dB against a 0.1 dB threshold.** `run_all.py` extends this to
L ∈ {16, 32, 64}; all nine cells pass, worst case 1.6e-07 dB.

This has to hold rather than merely happening to: MSE is a convex quadratic in the tap
vector, so it has exactly one stationary point. A disagreement would mean the training
loop is wrong, not that something interesting was found.

---

## 1. Gradient training specification

*(Feedback point 1 — the verification check depends on convergence, so here is everything
that determines it.)*

| | |
| --- | --- |
| Optimiser | `torch.optim.Adam`, one parameter: the tap vector `h` of length `L` |
| Learning rate | `1e-2` |
| Schedule | `CosineAnnealingLR`, `T_max` = number of steps, `eta_min = lr × 1e-3` |
| Initialisation | `h = 0` except `h[L//2] = 1.0` — a unit impulse at the centre tap, i.e. the filter starts as **pass-through**, not random |
| Steps — MSE | 1200 |
| Steps — psycho-acoustic loss as provided (μ=1) | 4000 |
| Steps — matched-distortion objective | 3000 |
| Stopping rule | **Fixed step count, no early stopping and no tolerance test** |
| Precision | float32 throughout |
| Batching | Full batch — all 48 training excerpts in every step; no mini-batching, no shuffling, so a run is deterministic given the seeded dataset |

**Convergence is verified, not assumed.** Both objectives are convex quadratics in `h`
(the FIR output is linear in the taps, the STFT is linear, and the masking threshold is
computed from the clean reference so it is a *constant* weight). Each therefore has a
unique minimiser available in closed form, and every gradient run is checked against it
rather than against a loss-plateau heuristic.

The step counts differ because the problems are differently conditioned: the MSE normal
equations have condition number **44**, the psycho-acoustic ones **1.7e3**.

**Known non-convergence, stated rather than hidden:** the μ=1 run does *not* fully
converge in 4000 steps — it is still roughly 1–2 dB of MSE from its own closed-form
optimum, travelling toward the degenerate near-silent solution. The conclusions rest on
the closed form, not on that run. The MSE run and the matched-distortion run both reach
their closed forms to the digits printed above.

---

## 2. Speech data: licence and how it is fetched

*(Feedback point 2 — so the reproducibility test can rebuild the split.)*

### Licence

| | |
| --- | --- |
| Corpus | **MS-SNSD** — Microsoft Scalable Noisy Speech Dataset |
| Source | `https://github.com/microsoft/MS-SNSD` |
| Licence | **MIT License**, Copyright (c) Microsoft Corporation — the repository and the `.wav` files it ships |
| Sample rate | 16 kHz (native; **no resampling anywhere in this project**) |
| Clean-speech filenames | VCTK convention, e.g. `p264_001.wav` — which is what makes a speaker-disjoint split possible |

Required citation:

> C. K. A. Reddy, E. Beyrami, J. Pool, R. Cutler, S. Srinivasan, J. Gehrke,
> "A scalable noisy speech dataset and online subjective test framework," *Interspeech*, 2019.

Only the clean speech is used for the main study. The noise types used in the extension
(`Babble`, `Typing`, `AirConditioner`) come from the same repository under the same licence.

### How the excerpts are fetched — by script, not a manual file list

`quick_run.py → fetch_speech()` performs a metadata-only clone and then checks out
exactly the files the split needs:

```python
TRAIN_SPK = ['p264', 'p247', 'p263', 'p283']          # 4 speakers
TEST_SPK  = ['p360', 'p347', 'p334', 'p314',
             'p339', 'p310']                           # 6 speakers, disjoint

git clone --depth 1 --filter=blob:none --no-checkout https://github.com/microsoft/MS-SNSD.git
# then, per speaker, sorted(...) and sliced:
#   first 60 utterances for each training speaker
#   first 12 utterances for each held-out speaker
git checkout HEAD -- <those paths>
```

`sorted()` plus a fixed slice makes the file set deterministic without pinning a list of
filenames. The blob-less clone avoids pulling all 23,000 files.

### How the dataset is built — `build_data.py`

1. **Trim silence.** 20 ms frames; keep frames above −45 dB relative to that file's peak.
2. **Concatenate** the surviving audio per speaker.
3. **Cut** into fixed 2 s excerpts; skip the first excerpt, then take 12 per training
   speaker and 5 per held-out speaker → **48 training, 30 held-out**.
4. **Remove DC**, then level each excerpt to **−26 dBFS RMS on the int16 scale**.
5. **Mix noise.** Zero-mean white Gaussian, scaled by power ratio to hit the target SNR
   exactly, with a seed derived per excerpt:

   ```python
   seed = (0 if train else 100000) + snr_index * 1000 + excerpt_index
   rng  = np.random.default_rng(seed)
   ```

6. **Save** to `data/dataset_3a.npz`. Everything downstream reads that file; nothing
   regenerates data.

**Evidence that it rebuilds identically:** a cold run (no cached clone, no cached `.npz`)
and a warm run produce the same held-out MSE to all printed digits — 57.8444 / 55.0838 /
51.9871 dB. Realised SNRs come out at 0.000 / 5.000 / 10.000 dB.

---

## 3. Sampling rate and STFT settings

*(Feedback point 3 — and confirmation that they match the 16 kHz data.)*

| | |
| --- | --- |
| Data sample rate | **16 kHz** throughout, no resampling |
| `fs` passed to the loss | **16000** — `percloss(clean, est, fs=16000)` |
| FFT size | 2048 (**128 ms** at 16 kHz) |
| Hop | 1024 (**64 ms**, 50 % overlap) |
| Window | Hann, length 2048 |
| Normalisation | `normalized=True` |
| Padding | `center=True` (torch default) |
| Output | `return_complex=True` |

These are the settings inside the provided `psyacloss_torch.percloss`; we did not change
them. **`fs` matters and is matched:** the psycho-acoustic model uses it for the Bark-band
mapping and the threshold-in-quiet curve, so passing 16000 with 16 kHz audio is what keeps
the critical bands aligned with the real frequency axis.

**Two confirmations that the settings match the data:**

1. Our cached-threshold implementation reproduces the provided `percloss` **bit-exactly**
   (relative difference `0.0e+00`). That could not hold if any STFT parameter differed.
2. Median `|X| / mT` on held-out speech is **−2.68 dB**. This confirms the model is
   operating in its signal-adaptive regime at our amplitude scale — the signal-dependent
   masking term exceeds the threshold in quiet in 98.8 % of Bark bins.

### A consequence worth flagging: amplitude scale

The model places the threshold in quiet at `10**((LTQ-60)/20)` in the magnitude domain of
a `normalized=True` STFT — it assumes **int16-scale samples**. Signals are therefore kept
on that scale rather than peak-normalised to ±1. Normalising to ±1 would drop the whole
signal ~90 dB, push it under the hearing threshold, and the masking model would stop
responding to the signal at all.

---

## Repository layout

| File | Purpose |
| --- | --- |
| `quick_run.py` | Fast verification check from a clean checkout (~219 s cold) |
| `common.py` | STFT matching `percloss`, cached-threshold loss, FIR + alignment, metrics, mixing |
| `build_data.py` | Speaker-disjoint split, excerpts, levelling, seeded noise → `dataset_3a.npz` |
| `filters.py` | Wiener normal equations, Wiener–Hopf, gradient descent, closed form of the psy optimum |
| `run_all.py` | Full sweep: 3 lengths × 3 SNRs × all methods, μ matching, trade-off curves, sensitivity tests |
| `independent_metrics.py` | PESQ, STOI, paired Wilcoxon tests |
| `extension.py` | Unseen-noise generalisation (babble, typing, air conditioner) |
| `make_plots.py`, `export_audio.py` | Figures and listening files |
| `verify_loss.py` | Cached loss vs provided `percloss`; threshold adaptivity |
| `t2_diagnose.py`, `t3_floor.py`, `t5a_cancel.py` | Diagnostics behind the degeneracy finding |
| `make_report.py` | Regenerates `FIR_psychoacoustic_3a_RESULTS.md` from stored results |

Run order for the full study: `build_data.py` → `verify_loss.py` → `run_all.py` →
`make_plots.py` → `export_audio.py` → `independent_metrics.py` → `extension.py`.

### Dependencies

```
torch  scipy  numpy  soundfile  pesq  pystoi  matplotlib
```

`psylib/` holds `psyacloss_torch.py` and `psyacmodel_torch.py` from
`TUIlmenauAMS/Python-Audio-Coder`. It is **not** vendored here — `quick_run.py` fetches it,
or set `PSYLIB_DIR` to point at your own copy. `MSSNSD_DIR` likewise overrides where
MS-SNSD is looked for.

---

## Headline finding so far

The psycho-acoustic loss, used exactly as provided, is **minimised by outputting almost
nothing**. Held-out at 5 dB:

| output | psycho-acoustic loss |
| --- | --- |
| pass the noisy signal through | 8790.60 |
| Wiener filter | 375.30 |
| **mute everything (h = 0)** | **1.16** |

The loss measures how audible the *error* is relative to the threshold the clean signal
produces. A broadband signal largely masks itself — median `|X|/mT` = −2.68 dB — so
deleting the speech reads as "just at threshold" and costs ≈1 per bin, while noise in a
spectral valley sits 30–40 dB above threshold and costs 10³–10⁴. It is a noise-audibility
measure with no meaningful signal-preservation term.

This was named as the project's main risk in the proposal, and the planned fallback
applies: report it as a result in its own right, and compare the two filters at **equal
speech distortion** rather than unconstrained.
