"""
Extension: does the psycho-acoustic-loss filter generalise to an unseen noise type?

Both filters are fitted on speech in WHITE noise, then tested on three noise types
they have never seen.  For each type an oracle filter is also refitted on that noise,
giving the ceiling, so the mismatch penalty can be separated from the difficulty of
the noise itself.

The question is not which filter is better in the matched case (answered already:
they are equivalent) but whether the masking weighting changes how gracefully the
filter degrades when the noise statistics move.
"""
import os, sys, json, glob
import numpy as np, torch, soundfile as sf
from scipy import stats
from pesq import pesq
from pystoi import stoi

sys.path.insert(0, os.path.dirname(__file__))
from common import *
from filters import wiener_normal_equations
from run_all import build_grams, solve_mu, train_distortion_db, match_mu

NOISE_DIR = '/home/claude/repo_untrusted/MS-SNSD/noise_train'
TYPES = ['Babble', 'Typing', 'AirConditioner']
L = 32
SNR_LIST = [0, 5, 10]
OUT = '/home/claude/work/proj/results'


def load_noise(ntype):
    segs = []
    for f in sorted(glob.glob(f'{NOISE_DIR}/{ntype}_*.wav')):
        x, fs = sf.read(f)
        assert fs == FS, (f, fs)
        x = np.asarray(x, float)
        segs.append(x.mean(1) if x.ndim > 1 else x)
    return segs


def mix_type(clean, segs, snr_db, rng):
    """Take a random slice of a random noise file, scale to the target SNR."""
    s = segs[rng.integers(len(segs))]
    while len(s) < len(clean):
        s = np.concatenate([s, s])
    o = rng.integers(0, len(s) - len(clean) + 1)
    v = s[o:o + len(clean)].copy()
    v -= v.mean()
    if np.mean(v ** 2) < 1e-12:
        v = rng.standard_normal(len(clean))
    v *= np.sqrt(np.mean(clean ** 2) / np.mean(v ** 2) / 10 ** (snr_db / 10))
    return clean + v


def metrics(h, clean, noisy):
    out = {k: [] for k in ('mse_db', 'si_sdr', 'percloss', 'pesq', 'stoi')}
    for c, y in zip(clean, noisy):
        e = apply_fir_np(y, h)
        out['mse_db'].append(10 * np.log10(np.mean((c - e) ** 2) + 1e-30))
        out['si_sdr'].append(si_sdr(c, e))
        out['percloss'].append(float(percloss_ref(torch.from_numpy(c).float(),
                                                  torch.from_numpy(e).float())))
        cn, en = c / INT16, np.clip(e / INT16, -1, 1)
        try:
            out['pesq'].append(pesq(FS, cn, en, 'wb'))
        except Exception:
            out['pesq'].append(np.nan)
        out['stoi'].append(stoi(cn, en, FS, extended=False))
    return {k: np.array(v) for k, v in out.items()}


def main():
    d = np.load('data/dataset_3a.npz')
    ctr, cte = d['train_clean'], d['test_clean']
    F = np.load(f'{OUT}/filters.npz')

    results, per_exc = {}, {}
    for ntype in TYPES:
        segs = load_noise(ntype)
        print(f'\n=== {ntype}  ({len(segs)} files) ===')
        for si, snr in enumerate(SNR_LIST):
            # test mixtures (held-out speech, this noise type)
            rng = np.random.default_rng(900000 + si * 1000 + TYPES.index(ntype))
            yte_n = np.stack([mix_type(cte[i], segs, snr, rng) for i in range(len(cte))])
            got = 10 * np.log10((cte ** 2).mean() / ((yte_n - cte) ** 2).mean())
            # training mixtures for the oracle refit
            rngt = np.random.default_rng(800000 + si * 1000 + TYPES.index(ntype))
            ytr_n = np.stack([mix_type(ctr[i], segs, snr, rngt) for i in range(len(ctr))])

            # oracle: refit on this noise type
            hw_o = wiener_normal_equations(ctr, ytr_n, L)
            G = build_grams(ctr, ytr_n, L, kinds=('psy',))
            mu_o, hp_o = match_mu(G['psy'], L, ctr, train_distortion_db(hw_o, ctr))

            row = {}
            cand = [('noisy', np.eye(L)[L // 2]),
                    ('wiener_white', F[f'L{L}_snr{snr}_wiener_ne']),
                    ('psy_white', F[f'L{L}_snr{snr}_psy_matched']),
                    ('wiener_oracle', hw_o),
                    ('psy_oracle', hp_o)]
            for name, h in cand:
                m = metrics(h, cte, yte_n)
                per_exc[f'{ntype}_{snr}_{name}'] = {k: v.tolist() for k, v in m.items()}
                row[name] = {k: float(np.nanmean(v)) for k, v in m.items()}
            results[f'{ntype}_{snr}'] = dict(row, realised_snr=float(got), mu_oracle=float(mu_o))

            print(f'  {snr:2d} dB (realised {got:5.2f})  mu*_oracle={mu_o:.3g}')
            print(f'    {"filter":16s} {"MSE dB":>8s} {"SI-SDR":>8s} {"psyloss":>9s} {"PESQ":>6s} {"STOI":>6s}')
            for name, _ in cand:
                r = row[name]
                print(f'    {name:16s} {r["mse_db"]:8.2f} {r["si_sdr"]:8.2f} '
                      f'{r["percloss"]:9.1f} {r["pesq"]:6.3f} {r["stoi"]:6.3f}')

    json.dump(results, open(f'{OUT}/extension.json', 'w'), indent=1)
    json.dump(per_exc, open(f'{OUT}/extension_per_excerpt.json', 'w'))

    # ---- the question: which filter loses more when the noise is unseen?
    print('\n\n=== generalisation gap: white-trained minus oracle (same noise type) ===')
    print(f'{"noise":16s} {"SNR":>4s} {"Wiener dSI-SDR":>15s} {"Psy dSI-SDR":>13s} '
          f'{"Wiener dPESQ":>13s} {"Psy dPESQ":>11s}')
    for ntype in TYPES:
        for snr in SNR_LIST:
            r = results[f'{ntype}_{snr}']
            print(f'{ntype:16s} {snr:4d} {r["wiener_white"]["si_sdr"]-r["wiener_oracle"]["si_sdr"]:15.3f} '
                  f'{r["psy_white"]["si_sdr"]-r["psy_oracle"]["si_sdr"]:13.3f} '
                  f'{r["wiener_white"]["pesq"]-r["wiener_oracle"]["pesq"]:13.4f} '
                  f'{r["psy_white"]["pesq"]-r["psy_oracle"]["pesq"]:11.4f}')

    print('\n=== paired: psy_white minus wiener_white on unseen noise (n=30) ===')
    for ntype in TYPES:
        for snr in SNR_LIST:
            a = np.array(per_exc[f'{ntype}_{snr}_wiener_white']['si_sdr'])
            b = np.array(per_exc[f'{ntype}_{snr}_psy_white']['si_sdr'])
            pa = np.array(per_exc[f'{ntype}_{snr}_wiener_white']['percloss'])
            pb = np.array(per_exc[f'{ntype}_{snr}_psy_white']['percloss'])
            print(f'  {ntype:16s} {snr:2d} dB  SI-SDR {np.mean(b-a):+.3f} dB '
                  f'(p={stats.wilcoxon(b-a).pvalue:.1e})   '
                  f'psyloss {np.mean(pb-pa):+8.1f} (p={stats.wilcoxon(pb-pa).pvalue:.1e})')


if __name__ == '__main__':
    main()
