"""Why the psy loss degenerates, and a dynamic-range floor that fixes it.

The loss weight is 1/mT^2.  Because mT is the threshold *produced by the clean
signal*, |C|/mT has a median of only -2.7 dB: an error as large as the whole
signal is scored as "just at the threshold", cost ~1 per bin.  Noise sitting in
a spectral valley is 30-40 dB above threshold, cost ~1e3-1e4 per bin.  So the
loss is a noise-audibility measure with almost no signal-preservation term.

Floor: mT' = max(mT, 10^(-D/20) * rms|C|).  Errors more than D dB below the
average spectral level of the signal stop being counted, which is a crude stand-in
for the absolute threshold of hearing at a given playback level.  D = inf is the
loss exactly as provided.
"""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from filters import *
from scipy.linalg import solve

d = np.load('data/dataset_3a.npz')
ctr, ytr = d['train_clean'], d['train_noisy']
cte, yte = d['test_clean'], d['test_noisy']
L, si = 32, 1


def floored_mT(clean_t, D):
    mT = masking_threshold(clean_t)
    if np.isinf(D):
        return mT
    ref = torch.sqrt(torch.mean(torch.abs(stft(clean_t)) ** 2))
    return torch.clamp(mT, min=float(10 ** (-D / 20) * ref))


def psy_closed_form_D(clean, noisy, L, D):
    Q = np.zeros((L, L)); cv = np.zeros(L); eye = torch.eye(L)
    for c, y in zip(clean, noisy):
        ct_ = torch.from_numpy(c).float(); yt_ = torch.from_numpy(y).float()
        with torch.no_grad():
            m = floored_mT(ct_, D)
            X = stft(ct_) / m
            S = stft(torch.stack([apply_fir_t(yt_, eye[k]) for k in range(L)])) / m
            Sf = S.reshape(L, -1)
            Q += torch.real(Sf @ Sf.conj().T).numpy().astype(np.float64)
            cv += torch.real(Sf @ X.reshape(-1).conj()).numpy().astype(np.float64)
    Q += 1e-10 * np.trace(Q) / L * np.eye(L)
    return solve(Q, cv, assume_a='pos')


def evaluate(h, n=15):
    m, s, p = [], [], []
    for i in range(n):
        est = apply_fir_np(yte[si, i], h)
        m.append(nmse_db(cte[i], est)); s.append(si_sdr(cte[i], est))
        p.append(float(percloss_ref(torch.from_numpy(cte[i]).float(),
                                    torch.from_numpy(est).float())))
    return np.mean(m), np.mean(s), np.mean(p)


hW = wiener_normal_equations(ctr, ytr[si], L)
rows = [('Wiener / MSE', hW, np.nan)]
for D in (20., 30., 40., 50., 60., np.inf):
    h = psy_closed_form_D(ctr, ytr[si], L, D)
    rows.append((f'psy  D={D:g} dB', h, D))

print(f'{"method":16s} {"NMSE dB":>9s} {"SI-SDR dB":>10s} {"percloss":>11s} {"sum(h)":>8s} {"||h||":>7s}')
hmute = np.zeros(L)
for name, h, D in rows:
    m, s, p = evaluate(h)
    print(f'{name:16s} {m:9.3f} {s:10.3f} {p:11.2f} {h.sum():8.3f} {np.linalg.norm(h):7.3f}')
m, s, p = evaluate(hmute)
print(f'{"mute (h=0)":16s} {m:9.3f} {s:10.3f} {p:11.2f} {0:8.3f} {0:7.3f}')
m, s, p = evaluate(np.eye(L)[L // 2])
print(f'{"passthrough":16s} {m:9.3f} {s:10.3f} {p:11.2f} {1:8.3f} {1:7.3f}')
