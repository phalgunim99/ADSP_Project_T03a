"""
Common utilities for the FIR denoiser study (variant 3a: speech in white noise).

Conventions
-----------
* Signals are kept on the int16 amplitude scale (full scale = 32768), because the
  psycho-acoustic model in Python-Audio-Coder places the absolute threshold of
  hearing at 10**((LTQ-60)/20) in the magnitude domain of a `normalized=True`
  STFT.  Feeding peak-normalised (+-1) audio would push the whole signal below
  the threshold in quiet and the masking threshold would stop being
  signal-adaptive.  The repo's own demo (psyacloss_torch.__main__) likewise
  feeds raw int16 wav values.
* FIR alignment: with d = L//2, the filter output is
      out[n] = sum_k h[k] * y[n + d - k]   (= (h * y)[n + d])
  which is compared against clean[n].  Identical in numpy and torch.
"""
import os
import numpy as np
import torch
import torch.nn.functional as F

import sys
_HERE = os.path.dirname(os.path.abspath(__file__))
PSYLIB = os.environ.get('PSYLIB_DIR', os.path.join(_HERE, 'psylib'))
for _p in (PSYLIB, os.path.join(PSYLIB, 'PythonPsychoacoustics')):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
import psyacloss_torch as PL          # provided reference implementation

FS = 16000
NFFT = 2048
HOP = NFFT // 2
INT16 = 32768.0
SNRS = (0.0, 5.0, 10.0)

_WIN = torch.hann_window(NFFT)


# ----------------------------------------------------------------- STFT / loss
def stft(x):
    """Exactly the STFT used inside psyacloss_torch.percloss."""
    return torch.stft(x, n_fft=NFFT, hop_length=HOP, return_complex=True,
                      normalized=True, window=_WIN)


def masking_threshold(clean):
    """mT for one mono excerpt (shape [F, T]); constant w.r.t. the filter."""
    return PL.psyacthresh_torch(stft(clean), FS)


def percloss_cached(clean_stft, est, mT):
    """percloss with a pre-computed masking threshold.

    Mathematically identical to psyacloss_torch.percloss(clean, est, FS);
    verified against it in verify_loss().  Batched over the leading dim.
    """
    return torch.mean(torch.abs((clean_stft - stft(est)) / mT) ** 2)


def percloss_ref(clean, est):
    """The provided reference loss, one excerpt at a time."""
    return PL.percloss(clean, est, FS)


# ------------------------------------------------------------------ FIR filter
def apply_fir_t(y, h):
    """Torch. y: [B, N] or [N], h: [L]. Returns output aligned with clean[0:N]."""
    squeeze = (y.dim() == 1)
    if squeeze:
        y = y[None, :]
    L = h.shape[0]
    d = L // 2
    N = y.shape[-1]
    full = F.conv1d(y[:, None, :], h.flip(0)[None, None, :], padding=L - 1)[:, 0, :]
    out = full[:, d:d + N]
    return out[0] if squeeze else out


def apply_fir_np(y, h):
    L = len(h)
    d = L // 2
    return np.convolve(y, h)[d:d + len(y)]


def design_matrix(y, L):
    """Y[n, k] = y[n + d - k], zero-padded; so Y @ h == apply_fir_np(y, h)."""
    d = L // 2
    N = len(y)
    yp = np.concatenate([np.zeros(L), y, np.zeros(L)])
    idx = np.arange(N)[:, None] + d - np.arange(L)[None, :] + L
    return yp[idx]


# --------------------------------------------------------------------- metrics
def mse_db(clean, est):
    e = np.asarray(clean, float) - np.asarray(est, float)
    return 10 * np.log10(np.mean(e ** 2) + 1e-30)


def nmse_db(clean, est):
    """Error power relative to clean power -> -SNR of the residual, in dB."""
    c = np.asarray(clean, float)
    e = c - np.asarray(est, float)
    return 10 * np.log10((np.mean(e ** 2) + 1e-30) / (np.mean(c ** 2) + 1e-30))


def si_sdr(clean, est):
    c = np.asarray(clean, float)
    e = np.asarray(est, float)
    c = c - c.mean()
    e = e - e.mean()
    alpha = np.dot(e, c) / (np.dot(c, c) + 1e-30)
    target = alpha * c
    noise = e - target
    return 10 * np.log10((np.dot(target, target) + 1e-30) / (np.dot(noise, noise) + 1e-30))


# ------------------------------------------------------------------- mixing
def mix_at_snr(clean, snr_db, rng):
    """Additive white Gaussian noise at the requested SNR (power ratio)."""
    n = rng.standard_normal(len(clean))
    pc = np.mean(clean ** 2)
    pn = np.mean(n ** 2)
    n = n * np.sqrt(pc / pn / 10 ** (snr_db / 10))
    return clean + n, n
