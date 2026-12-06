"""Independent perceptual evaluation + paired significance tests.

The headline perceptual result so far is circular: the masking-weighted filter was
fitted to minimise percloss, then reported as better on percloss.  PESQ (quality)
and STOI (intelligibility) were not optimised against by either filter, so they are
an outside opinion.  Paired tests over the 30 held-out excerpts turn "never worse"
into a claim with a p-value.
"""
import os, sys, json
import numpy as np, torch
from pesq import pesq
from pystoi import stoi
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from common import *

R = '/home/claude/work/proj/results'
F = np.load(f'{R}/filters.npz')
d = np.load('/home/claude/work/proj/data/dataset_3a.npz')
cte, yte = d['test_clean'], d['test_noisy']
SNRS_ = [0, 5, 10]
L = 32
METHODS = [('noisy', None), ('wiener_ne', 'wiener_ne'),
           ('psy_matched', 'psy_matched'), ('psy_mu1', 'psy_mu1')]


def all_metrics(clean, est):
    c = clean / INT16
    e = np.clip(est / INT16, -1, 1)
    out = {}
    try:
        out['pesq'] = float(pesq(FS, c, e, 'wb'))
    except Exception:
        out['pesq'] = float('nan')          # PESQ rejects degenerate/silent input
    try:
        out['stoi'] = float(stoi(c, e, FS, extended=False))
    except Exception:
        out['stoi'] = float('nan')
    out['si_sdr'] = si_sdr(clean, est)
    out['mse_db'] = 10 * np.log10(np.mean((clean - est) ** 2) + 1e-30)
    out['percloss'] = float(percloss_ref(torch.from_numpy(clean).float(),
                                         torch.from_numpy(est).float()))
    return out


per = {}
for si, snr in enumerate(SNRS_):
    for name, key in METHODS:
        h = np.eye(L)[L // 2] if key is None else F[f'L{L}_snr{snr}_{key}']
        rows = [all_metrics(cte[i], apply_fir_np(yte[si, i], h)) for i in range(cte.shape[0])]
        per[(snr, name)] = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        m = per[(snr, name)]
        print(f'{snr:2d} dB  {name:12s}  PESQ {np.nanmean(m["pesq"]):5.3f}  '
              f'STOI {np.nanmean(m["stoi"]):5.3f}  SI-SDR {m["si_sdr"].mean():6.2f}  '
              f'psy {m["percloss"].mean():8.1f}', flush=True)

print('\n=== paired tests: masking-weighted minus Wiener, n=30 held-out excerpts ===')
print(f'{"SNR":>4s} {"metric":10s} {"mean diff":>11s} {"95% CI":>20s} {"Wilcoxon p":>11s} {"wins":>7s}')
summary = {}
for snr in SNRS_:
    a, b = per[(snr, 'wiener_ne')], per[(snr, 'psy_matched')]
    for k in ('pesq', 'stoi', 'si_sdr', 'mse_db', 'percloss'):
        x, y = a[k], b[k]
        ok = np.isfinite(x) & np.isfinite(y)
        diff = y[ok] - x[ok]
        n = len(diff)
        ci = stats.t.interval(0.95, n - 1, loc=diff.mean(), scale=stats.sem(diff)) \
            if diff.std() > 0 else (diff.mean(), diff.mean())
        try:
            p = stats.wilcoxon(diff).pvalue
        except Exception:
            p = float('nan')
        better = (diff < 0).sum() if k in ('mse_db', 'percloss') else (diff > 0).sum()
        print(f'{snr:4d} {k:10s} {diff.mean():+11.4f} [{ci[0]:+8.4f},{ci[1]:+8.4f}] {p:11.2e} {better:4d}/{n}')
        summary[f'{snr}_{k}'] = dict(mean_diff=float(diff.mean()), ci=[float(ci[0]), float(ci[1])],
                                     p=float(p), wins=int(better), n=int(n))
    print()

json.dump(summary, open(f'{R}/paired_tests.json', 'w'), indent=1)
json.dump({f'{s}_{n}': {k: v.tolist() for k, v in m.items()} for (s, n), m in per.items()},
          open(f'{R}/per_excerpt_metrics.json', 'w'))
print('saved paired_tests.json and per_excerpt_metrics.json')
