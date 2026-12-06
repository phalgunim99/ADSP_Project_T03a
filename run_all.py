"""
Variant 3a: speech in white noise.  Full experiment.

Methods
  wiener_ne     closed-form Wiener, normal equations      h=(A^T A)^-1 A^T x   (Ch 12.2)
  wiener_hopf   same filter from correlations             h=R_yy^-1 r_xy
  gd_mse        same FIR, gradient descent on MSE         -> must match wiener_ne
  gd_psy_mu1    same FIR, gradient descent on percloss    (the loss exactly as provided)
  psy_mu1       closed-form minimiser of percloss         (verifies gd_psy_mu1)
  psy_matched   masking-weighted filter at the SAME speech distortion as Wiener
  gd_psy_matched  gradient-descent version of the above

Ablations
  pooled        one filter for all three SNRs (fixed) vs one per SNR (signal-adapted)
  ltq_only      masking component switched off: fixed threshold-in-quiet weighting
"""
import os, sys, json, time
import numpy as np, torch
from scipy.linalg import solve
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(__file__))
from common import *
from filters import wiener_normal_equations, wiener_hopf, train_gd
import psyacmodel_torch as PM

OUT = '/home/claude/work/proj/results'
os.makedirs(OUT, exist_ok=True)
LS = (16, 32, 64)
GD_PSY_LS = (32,)          # full GD for the psycho-acoustic objective at this length


# ---------------------------------------------------------------- weightings
def ltq_curve():
    """Threshold in quiet mapped to the N+1 linear bins (no signal-dependent masking)."""
    nfilts = 64
    W = PM.mapping2barkmat_torch(FS, nfilts, NFFT)
    W_inv = PM.mappingfrombarkmat_torch(W, NFFT)
    maxbark = PM.hz2bark_torch(torch.tensor(FS / 2.0))
    barks = torch.arange(0, nfilts) * (maxbark / (nfilts - 1))
    f = PM.bark2hz_torch(barks) + 1e-6
    LTQ = torch.clip(3.64 * (f / 1000.) ** -0.8 - 6.5 * torch.exp(-0.6 * (f / 1000. - 3.3) ** 2.)
                     + 1e-3 * ((f / 1000.) ** 4.), -20, 120)
    return PM.mappingfrombark_torch(10.0 ** ((LTQ - 60) / 20), W_inv, NFFT)


LTQ_BINS = ltq_curve()


def weights_for(clean_t, kind):
    if kind == 'mse':
        return None
    if kind == 'psy':
        return 1.0 / masking_threshold(clean_t)
    if kind == 'ltq':
        T = clean_t.shape[-1] // HOP + 1
        return (1.0 / LTQ_BINS)[:, None].expand(NFFT // 2 + 1, stft(clean_t).shape[1]).contiguous()
    raise ValueError(kind)


# ------------------------------------------------------------------- grams
def build_grams(clean, noisy, L, kinds=('mse', 'psy')):
    """Qc, qc, Qn per weighting, accumulated over the training excerpts."""
    G = {k: [np.zeros((L, L)), np.zeros(L), np.zeros((L, L))] for k in kinds}
    eye = torch.eye(L)
    for c, y in zip(clean, noisy):
        ct_ = torch.from_numpy(c).float()
        nt_ = torch.from_numpy(y - c).float()
        with torch.no_grad():
            C = stft(ct_)
            Cb = stft(torch.stack([apply_fir_t(ct_, eye[k]) for k in range(L)]))
            Nb = stft(torch.stack([apply_fir_t(nt_, eye[k]) for k in range(L)]))
            for k in kinds:
                Wt = weights_for(ct_, k)
                Cw = (Cb if Wt is None else Cb * Wt).reshape(L, -1)
                Nw = (Nb if Wt is None else Nb * Wt).reshape(L, -1)
                tw = (C if Wt is None else C * Wt).reshape(-1)
                G[k][0] += torch.real(Cw @ Cw.conj().T).numpy().astype(np.float64)
                G[k][1] += torch.real(Cw @ tw.conj()).numpy().astype(np.float64)
                G[k][2] += torch.real(Nw @ Nw.conj().T).numpy().astype(np.float64)
    return G


def solve_mu(gram, mu, L):
    Qc, qc, Qn = gram
    Q = mu * Qc + Qn
    Q = Q + 1e-10 * np.trace(Q) / L * np.eye(L)
    return solve(Q, mu * qc, assume_a='pos')


def train_distortion_db(h, clean):
    dc = [np.mean((c - apply_fir_np(c, h)) ** 2) for c in clean]
    pc = np.mean(clean ** 2)
    return 10 * np.log10(np.mean(dc) / pc)


def match_mu(gram, L, clean, target_db):
    """Pick mu so the masking-weighted filter has Wiener's speech distortion."""
    f = lambda lm: train_distortion_db(solve_mu(gram, 10 ** lm, L), clean) - target_db
    lo, hi = -2.0, 14.0
    if f(lo) * f(hi) > 0:
        return 10 ** hi, solve_mu(gram, 10 ** hi, L)
    lm = brentq(f, lo, hi, xtol=1e-4)
    return 10 ** lm, solve_mu(gram, 10 ** lm, L)


# -------------------------------------------------------------- evaluation
def evaluate(h, clean, noisy):
    per = {k: [] for k in ('mse_db', 'nmse_db', 'si_sdr', 'percloss', 'dist_db', 'noise_db')}
    pc = np.mean(clean ** 2)
    for c, y in zip(clean, noisy):
        est = apply_fir_np(y, h)
        per['mse_db'].append(10 * np.log10(np.mean((c - est) ** 2) + 1e-30))
        per['nmse_db'].append(nmse_db(c, est))
        per['si_sdr'].append(si_sdr(c, est))
        per['percloss'].append(float(percloss_ref(torch.from_numpy(c).float(),
                                                  torch.from_numpy(est).float())))
        per['dist_db'].append(10 * np.log10(np.mean((c - apply_fir_np(c, h)) ** 2) / pc + 1e-30))
        per['noise_db'].append(10 * np.log10(np.mean(apply_fir_np(y - c, h) ** 2) / pc + 1e-30))
    out = {k: float(np.mean(v)) for k, v in per.items()}
    out['percloss_median'] = float(np.median(per['percloss']))
    out['mse_db_std'] = float(np.std(per['mse_db']))
    out['si_sdr_std'] = float(np.std(per['si_sdr']))
    out['n'] = len(clean)
    return out, per


def main():
    d = np.load('data/dataset_3a.npz')
    ctr, ytr, cte, yte = d['train_clean'], d['train_noisy'], d['test_clean'], d['test_noisy']
    snrs = list(d['snrs'])
    print(f'train {ctr.shape}  held-out {cte.shape}  SNRs {snrs}')

    results, filters, curves, tradeoffs = {}, {}, {}, {}

    for L in LS:
        for si, snr in enumerate(snrs):
            tag = f'L{L}_snr{int(snr)}'
            t0 = time.time()
            print(f'\n=== {tag} ===')
            G = build_grams(ctr, ytr[si], L, kinds=('mse', 'psy', 'ltq'))
            print(f'  grams {time.time()-t0:.0f}s')

            hs = {}
            hs['wiener_ne'] = wiener_normal_equations(ctr, ytr[si], L)
            hs['wiener_hopf'] = wiener_hopf(ctr, ytr[si], L)
            hs['psy_mu1'] = solve_mu(G['psy'], 1.0, L)

            dW = train_distortion_db(hs['wiener_ne'], ctr)
            mu_p, hs['psy_matched'] = match_mu(G['psy'], L, ctr, dW)
            mu_l, hs['ltq_matched'] = match_mu(G['ltq'], L, ctr, dW)
            print(f'  Wiener train distortion {dW:.2f} dB -> mu*(psy)={mu_p:.3g}  mu*(ltq)={mu_l:.3g}')

            # gradient descent
            hs['gd_mse'], c1 = train_gd(ctr, ytr[si], L, 'mse', steps=1200, lr=1e-2, log_every=25)
            curves[f'{tag}_gd_mse'] = c1
            if L in GD_PSY_LS:
                hs['gd_psy_mu1'], c2 = train_gd(ctr, ytr[si], L, 'psy', steps=4000, lr=1e-2, log_every=25)
                curves[f'{tag}_gd_psy_mu1'] = c2
                hs['gd_psy_matched'], c3 = train_gd_mu(ctr, ytr[si], L, mu_p, steps=3000, lr=1e-2)
                curves[f'{tag}_gd_psy_matched'] = c3

            # how close did gradient descent get to the exact minimiser?
            gaps = {}
            for gdn, cfn in (('gd_mse', 'wiener_ne'), ('gd_psy_mu1', 'psy_mu1'),
                             ('gd_psy_matched', 'psy_matched')):
                if gdn in hs:
                    a, _ = evaluate(hs[gdn], cte, yte[si])
                    b, _ = evaluate(hs[cfn], cte, yte[si])
                    gaps[gdn] = {'d_mse_db': a['mse_db'] - b['mse_db'],
                                 'max_abs_dh': float(np.abs(hs[gdn] - hs[cfn]).max()),
                                 'percloss_gd': a['percloss'], 'percloss_closed': b['percloss']}
            results[f'{tag}_gdgaps'] = gaps
            print('  GD gaps vs closed form:', {k: round(v['d_mse_db'], 5) for k, v in gaps.items()})

            for name, h in hs.items():
                m, _ = evaluate(h, cte, yte[si])
                results[f'{tag}_{name}'] = m
                filters[f'{tag}_{name}'] = h
                print(f'  {name:16s} MSE {m["mse_db"]:7.2f} dB  NMSE {m["nmse_db"]:6.2f}  '
                      f'SI-SDR {m["si_sdr"]:6.2f}  percloss {m["percloss"]:10.2f}  '
                      f'dist {m["dist_db"]:6.2f}  resn {m["noise_db"]:7.2f}')

            # reference rows
            for name, h in (('noisy', np.eye(L)[L // 2]), ('mute', np.zeros(L))):
                m, _ = evaluate(h, cte, yte[si])
                results[f'{tag}_{name}'] = m
            results[f'{tag}_mu_psy'] = {'mu': float(mu_p), 'mu_ltq': float(mu_l),
                                        'wiener_train_dist_db': float(dW)}

            # trade-off curve for the plot (L=32 only)
            if L == 32:
                tc = {}
                for kind in ('mse', 'psy'):
                    pts = []
                    for lm in np.linspace(-2, 10, 25):
                        h = solve_mu(G[kind], 10 ** lm, L)
                        m, _ = evaluate(h, cte, yte[si])
                        pts.append([float(10 ** lm), m['dist_db'], m['noise_db'],
                                    m['mse_db'], m['si_sdr'], m['percloss']])
                    tc[kind] = pts
                tradeoffs[tag] = tc
            print(f'  total {time.time()-t0:.0f}s')

    # ---------------- ablation: one fixed filter for all SNRs (not SNR-adapted)
    print('\n=== pooled (fixed, SNR-agnostic) filters ===')
    for L in LS:
        cpool = np.concatenate([ctr] * len(snrs))
        ypool = np.concatenate([ytr[si] for si in range(len(snrs))])
        Gp = build_grams(cpool, ypool, L, kinds=('mse', 'psy'))
        hw = wiener_normal_equations(cpool, ypool, L)
        dW = train_distortion_db(hw, cpool)
        mu_p, hp = match_mu(Gp['psy'], L, cpool, dW)
        filters[f'L{L}_pooled_wiener'] = hw
        filters[f'L{L}_pooled_psy_matched'] = hp
        for si, snr in enumerate(snrs):
            for name, h in (('pooled_wiener', hw), ('pooled_psy_matched', hp)):
                m, _ = evaluate(h, cte, yte[si])
                results[f'L{L}_snr{int(snr)}_{name}'] = m
        print(f'  L={L}: pooled mu*={mu_p:.3g}')

    json.dump(results, open(f'{OUT}/results.json', 'w'), indent=1)
    json.dump({k: v for k, v in curves.items()}, open(f'{OUT}/curves.json', 'w'))
    json.dump(tradeoffs, open(f'{OUT}/tradeoffs.json', 'w'))
    np.savez(f'{OUT}/filters.npz', **filters)
    print('\nsaved results to', OUT)


# -------- GD on the distortion/noise weighted psycho-acoustic objective
def train_gd_mu(clean, noisy, L, mu, steps=4000, lr=3e-3, log_every=25):
    ct = torch.from_numpy(np.asarray(clean)).float()
    yt = torch.from_numpy(np.asarray(noisy)).float()
    nt = yt - ct
    with torch.no_grad():
        C = stft(ct)
        mT = torch.stack([masking_threshold(ct[i]) for i in range(ct.shape[0])])
    h = torch.zeros(L, requires_grad=True)
    with torch.no_grad():
        h[L // 2] = 1.0
    opt = torch.optim.Adam([h], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 1e-3)
    hist = []
    for s in range(steps):
        opt.zero_grad()
        Dw = (C - stft(apply_fir_t(ct, h))) / mT
        Nw = stft(apply_fir_t(nt, h)) / mT
        val = mu * torch.mean(torch.abs(Dw) ** 2) + torch.mean(torch.abs(Nw) ** 2)
        val.backward(); opt.step(); sched.step()
        if log_every and s % log_every == 0:
            hist.append((s, float(val.detach())))
    return h.detach().numpy().astype(np.float64), hist


if __name__ == '__main__':
    main()
