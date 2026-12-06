"""Verify the cached loss against the provided reference, and check that the
masking threshold is actually signal-adaptive at our listening level."""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *

d = np.load('data/dataset_3a.npz')
clean = d['test_clean']
noisy = d['test_noisy']

print('=== cached loss vs provided psyacloss_torch.percloss ===')
for i in (0, 7, 19):
    for si in (0, 2):
        c = torch.from_numpy(clean[i]).float()
        y = torch.from_numpy(noisy[si, i]).float()
        ref = float(percloss_ref(c, y))
        mT = masking_threshold(c)
        mine = float(percloss_cached(stft(c), y, mT))
        print(f'  exc {i:2d} snr {int(d["snrs"][si]):2d} dB  ref={ref:12.4f}  cached={mine:12.4f}'
              f'  rel.diff={abs(ref-mine)/ref:.2e}')

print('\n=== is the threshold signal-adaptive at RMS -26 dBFS (int16 scale)? ===')
# LTQ-only threshold = what you get when the spreading/masking part is removed
import psyacmodel_torch as PM
nfilts = 64
W = PM.mapping2barkmat_torch(FS, nfilts, NFFT)
W_inv = PM.mappingfrombarkmat_torch(W, NFFT)
maxbark = PM.hz2bark_torch(torch.tensor(FS / 2.0))
barks = torch.arange(0, nfilts) * (maxbark / (nfilts - 1))
f = PM.bark2hz_torch(barks) + 1e-6
LTQ = torch.clip(3.64 * (f / 1000.) ** -0.8 - 6.5 * torch.exp(-0.6 * (f / 1000. - 3.3) ** 2.)
                 + 1e-3 * ((f / 1000.) ** 4.), -20, 120)
quiet_bark = 10.0 ** ((LTQ - 60) / 20)

for scale, name in ((1.0, 'RMS -26 dBFS (as built)'), (10.0, '+20 dB louder'), (0.1, '-20 dB quieter')):
    c = torch.from_numpy(clean[0] * scale).float()
    mTb_full = []
    ys = stft(c)
    mT = PL.psyacthresh_torch(ys, FS)
    # recompute in bark to compare the two components directly
    spread = PM.spreadingfunctionmat_torch(PM.f_SP_dB_torch(FS / 2, nfilts), 0.8, nfilts)
    frac = []
    for m in range(ys.shape[1]):
        mXbark = PM.mapping2bark_torch(torch.abs(ys[:, m]), W, NFFT)
        mask = (torch.matmul(mXbark ** 0.8, spread ** 0.8)) ** (1 / 0.8)
        frac.append(float((mask > quiet_bark).float().mean()))
    print(f'  {name:24s}: masking exceeds quiet threshold in '
          f'{100*np.mean(frac):5.1f}% of bark bins;  mT median={float(mT.median()):.4g}')

print('\n=== loss ordering sanity: percloss should fall as SNR rises ===')
for si, snr in enumerate(d['snrs']):
    vals = []
    for i in range(6):
        c = torch.from_numpy(clean[i]).float()
        vals.append(float(percloss_ref(c, torch.from_numpy(noisy[si, i]).float())))
    print(f'  {int(snr):2d} dB noisy: mean percloss = {np.mean(vals):12.3f}')
