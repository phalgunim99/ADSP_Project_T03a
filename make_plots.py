import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import *

R = '/home/claude/work/proj/results'
FIG = '/home/claude/work/proj/figures'
os.makedirs(FIG, exist_ok=True)
res = json.load(open(f'{R}/results.json'))
F = np.load(f'{R}/filters.npz')
d = np.load('/home/claude/work/proj/data/dataset_3a.npz')
ctr, ytr, cte, yte = d['train_clean'], d['train_noisy'], d['test_clean'], d['test_noisy']
SNR_LIST = [0, 5, 10]

plt.rcParams.update({'font.size': 9, 'figure.dpi': 130, 'axes.grid': True,
                     'grid.alpha': .3, 'axes.axisbelow': True})
COL = {'wiener_ne': '#1f77b4', 'psy_matched': '#d62728', 'psy_mu1': '#7f7f7f',
       'ltq_matched': '#2ca02c', 'gd_mse': '#1f77b4', 'gd_psy_matched': '#d62728'}
LBL = {'wiener_ne': 'Wiener / MSE (closed form)', 'psy_matched': 'psycho-acoustic, matched distortion',
       'psy_mu1': 'psycho-acoustic loss as provided ($\\mu$=1)', 'ltq_matched': 'ablation: masking off (quiet threshold only)'}


def H_of(h, n=1024):
    w = np.linspace(0, np.pi, n)
    return w, np.exp(-1j * np.outer(w, np.arange(len(h)))) @ h


def welch(x, nfft=1024):
    n = len(x) // nfft
    X = np.fft.rfft(np.reshape(x[:n * nfft], (n, nfft)) * np.hanning(nfft), axis=1)
    return np.mean(np.abs(X) ** 2, axis=0)


# ---------------------------------------------------------------- 1. responses
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3), sharey=True)
for ax, snr in zip(axes, SNR_LIST):
    Sxx = np.mean([welch(c) for c in ctr], 0)
    Snn = np.mean([welch(y - c) for c, y in zip(ctr, ytr[SNR_LIST.index(snr)])], 0)
    fax = np.linspace(0, FS / 2, len(Sxx)) / 1000
    ax.plot(fax, 10 * np.log10(Sxx / (Sxx + Snn)), 'k--', lw=1.2, label='ideal gain $S_{xx}/(S_{xx}+S_{nn})$')
    for m in ('wiener_ne', 'psy_matched', 'psy_mu1'):
        h = F[f'L32_snr{snr}_{m}']
        w, H = H_of(h)
        ax.plot(w / np.pi * FS / 2000, 20 * np.log10(np.abs(H) + 1e-12), color=COL[m], lw=1.3, label=LBL[m])
    ax.set_title(f'{snr} dB SNR, L = 32'); ax.set_xlabel('frequency (kHz)'); ax.set_ylim(-45, 6)
axes[0].set_ylabel('gain (dB)')
axes[0].legend(fontsize=7, loc='lower left')
fig.tight_layout(); fig.savefig(f'{FIG}/fig1_responses.png'); plt.close(fig)

# -------------------------------------------- 2. responses vs filter length
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3), sharey=True)
for ax, L in zip(axes, (16, 32, 64)):
    Sxx = np.mean([welch(c) for c in ctr], 0)
    Snn = np.mean([welch(y - c) for c, y in zip(ctr, ytr[1])], 0)
    fax = np.linspace(0, FS / 2, len(Sxx)) / 1000
    ax.plot(fax, 10 * np.log10(Sxx / (Sxx + Snn)), 'k--', lw=1.2, label='ideal gain')
    for m in ('wiener_ne', 'psy_matched'):
        w, H = H_of(F[f'L{L}_snr5_{m}'])
        ax.plot(w / np.pi * FS / 2000, 20 * np.log10(np.abs(H) + 1e-12), color=COL[m], lw=1.3, label=LBL[m])
    ax.set_title(f'L = {L}, 5 dB SNR'); ax.set_xlabel('frequency (kHz)'); ax.set_ylim(-25, 4)
axes[0].set_ylabel('gain (dB)'); axes[0].legend(fontsize=7, loc='lower left')
fig.tight_layout(); fig.savefig(f'{FIG}/fig2_responses_vs_L.png'); plt.close(fig)

# ------------------------------------------------------------- 3. trade-off
tr = json.load(open(f'{R}/tradeoffs.json'))
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4))
for ax, snr in zip(axes, SNR_LIST):
    t = tr[f'L32_snr{snr}']
    for kind, col, lab in (('mse', '#1f77b4', 'MSE weighting'), ('psy', '#d62728', 'masking weighting')):
        p = np.array(t[kind])
        o = np.argsort(p[:, 1])
        ax.plot(p[o, 1], 10 * np.log10(p[o, 5]), '-o', ms=2.5, color=col, lw=1.2, label=lab)
    ax.set_xlim(-32, 1)
    for m, mk in (('wiener_ne', 's'), ('psy_matched', 'D'), ('psy_mu1', 'v'), ('mute', 'x'), ('noisy', '+')):
        k = f'L32_snr{snr}_{m}'
        if k in res:
            ax.plot(res[k]['dist_db'], 10 * np.log10(res[k]['percloss']), mk, ms=7, mew=1.6,
                    color='k', label=m.replace('_', ' '))
    ax.set_xlabel('speech distortion (dB rel. clean)')
    ax.set_title(f'{snr} dB SNR')
axes[0].set_ylabel('psycho-acoustic loss (dB)')
axes[0].legend(fontsize=6.5, ncol=2)
fig.tight_layout(); fig.savefig(f'{FIG}/fig3_tradeoff.png'); plt.close(fig)

# ---------------------------------------------------- 4. metrics vs L
mets = [('mse_db', 'held-out MSE (dB)'), ('si_sdr', 'SI-SDR (dB)'), ('percloss', 'psycho-acoustic loss (dB)')]
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.2))
for ax, (key, name) in zip(axes, mets):
    for m in ('wiener_ne', 'psy_matched', 'ltq_matched'):
        for snr, ls in zip(SNR_LIST, (':', '-', '--')):
            v = [res[f'L{L}_snr{snr}_{m}'][key] for L in (16, 32, 64)]
            if key == 'percloss':
                v = 10 * np.log10(v)
            ax.plot((16, 32, 64), v, ls, marker='o', ms=3, color=COL[m],
                    label=f'{LBL[m].split(",")[0].split("(")[0].strip()} @{snr}dB' if True else None)
    ax.set_xscale('log', base=2); ax.set_xticks([16, 32, 64]); ax.set_xticklabels([16, 32, 64])
    ax.set_xlabel('filter length L'); ax.set_ylabel(name)
axes[2].legend(fontsize=5.5, ncol=2)
fig.tight_layout(); fig.savefig(f'{FIG}/fig4_metrics_vs_L.png'); plt.close(fig)

# --------------------------------- 5. residual spectrum vs masking threshold
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
snr = 5
i = 0
c = torch.from_numpy(cte[i]).float()
mT = masking_threshold(c).numpy()
C = np.abs(stft(c).numpy())
freqs = np.fft.rfftfreq(NFFT, 1 / FS) / 1000
ax = axes[0]
ax.plot(freqs, 20 * np.log10(C.mean(1) + 1e-9), 'k', lw=1.2, label='clean speech')
ax.plot(freqs, 20 * np.log10(mT.mean(1) + 1e-9), 'k--', lw=1.2, label='masking threshold $m_T$')
for m in ('wiener_ne', 'psy_matched', 'psy_mu1'):
    est = apply_fir_np(yte[SNR_LIST.index(snr), i], F[f'L32_snr{snr}_{m}'])
    E = np.abs(stft(c - torch.from_numpy(est).float()).numpy())
    ax.plot(freqs, 20 * np.log10(E.mean(1) + 1e-9), color=COL[m], lw=1.1, label=LBL[m].split('(')[0])
ax.set_xlabel('frequency (kHz)'); ax.set_ylabel('magnitude (dB)'); ax.set_title('residual error vs masking threshold, 5 dB')
ax.legend(fontsize=6.5)
ax = axes[1]
for m in ('wiener_ne', 'psy_matched', 'psy_mu1'):
    est = apply_fir_np(yte[SNR_LIST.index(snr), i], F[f'L32_snr{snr}_{m}'])
    E = np.abs(stft(c - torch.from_numpy(est).float()).numpy())
    ax.plot(freqs, 20 * np.log10((E / mT).mean(1) + 1e-9), color=COL[m], lw=1.1, label=LBL[m].split('(')[0])
ax.axhline(0, color='k', ls='--', lw=1)
ax.set_xlabel('frequency (kHz)'); ax.set_ylabel('noise-to-mask ratio (dB)')
ax.set_title('error normalised by the threshold (0 dB = just audible)')
ax.legend(fontsize=6.5)
fig.tight_layout(); fig.savefig(f'{FIG}/fig5_residual_vs_threshold.png'); plt.close(fig)

# ------------------------------------------------- 6. impulse responses + GD
cur = json.load(open(f'{R}/curves.json'))
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2))
for m in ('wiener_ne', 'psy_matched'):
    axes[0].plot(F[f'L32_snr5_{m}'], marker='o', ms=3, color=COL[m], lw=1.1, label=LBL[m].split('(')[0])
axes[0].set_xlabel('tap'); axes[0].set_ylabel('h[k]'); axes[0].set_title('impulse response, L=32, 5 dB')
axes[0].legend(fontsize=7)
for k, c_ in cur.items():
    if 'L32_snr5' in k and len(c_):
        a = np.array(c_, float)
        axes[1].semilogy(a[:, 0], a[:, 1] / a[0, 1], lw=1.1, label=k.replace('L32_snr5_', ''))
axes[1].set_xlabel('gradient step'); axes[1].set_ylabel('loss (normalised to step 0)')
axes[1].set_title('gradient descent'); axes[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(f'{FIG}/fig6_impulse_and_gd.png'); plt.close(fig)

print('figures written to', FIG)
for f in sorted(os.listdir(FIG)):
    print(' ', f)
