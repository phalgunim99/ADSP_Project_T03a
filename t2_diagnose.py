import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from filters import *

d = np.load('data/dataset_3a.npz')
ctr, ytr = d['train_clean'], d['train_noisy']
cte, yte = d['test_clean'], d['test_noisy']
L, si = 32, 1

print('=== what does the psychoacoustic loss think of trivial outputs? (held-out, 5 dB) ===')
def pl_mean(f):
    v = []
    for i in range(10):
        est = f(i)
        v.append(float(percloss_ref(torch.from_numpy(cte[i]).float(),
                                    torch.from_numpy(np.asarray(est, float)).float())))
    return np.mean(v)

print(f'  output = clean                 : {pl_mean(lambda i: cte[i]):12.4f}')
print(f'  output = noisy (passthrough)   : {pl_mean(lambda i: yte[si,i]):12.4f}')
print(f'  output = all zeros (mute)      : {pl_mean(lambda i: np.zeros_like(cte[i])):12.4f}')
for g in (0.5, 0.1, 0.01, 0.001):
    print(f'  output = {g:5.3f} * noisy          : {pl_mean(lambda i, g=g: g*yte[si,i]):12.4f}')
    print(f'  output = {g:5.3f} * clean          : {pl_mean(lambda i, g=g: g*cte[i]):12.4f}')

print('\n=== where does the loss mass sit? (one excerpt, noisy input, 5 dB) ===')
c = torch.from_numpy(cte[0]).float(); y = torch.from_numpy(yte[si,0]).float()
mT = masking_threshold(c); C = stft(c); Y = stft(y)
w = (torch.abs((C - Y) / mT) ** 2)
tot = float(w.sum())
flat = w.reshape(-1).numpy()
order = np.argsort(flat)[::-1]
for frac in (0.001, 0.01, 0.1):
    k = max(1, int(frac * len(flat)))
    print(f'  top {frac*100:5.1f}% of bins carry {100*flat[order[:k]].sum()/tot:5.1f}% of the loss')
print('  mT: min %.3g  1%%ile %.3g  median %.3g  max %.3g' %
      (float(mT.min()), float(np.percentile(mT.numpy(),1)), float(mT.median()), float(mT.max())))
print('  |C|/mT  in dB: median %.1f  95%%ile %.1f' %
      (20*np.log10(float((torch.abs(C)/mT).median())+1e-12),
       20*np.log10(float(np.percentile((torch.abs(C)/mT).numpy(),95))+1e-12)))
# which frequency / which frames
bink = w.sum(1).numpy(); frm = w.sum(0).numpy()
freqs = np.fft.rfftfreq(NFFT, 1/FS)
print('  loss-weighted mean frequency: %.0f Hz;  top bin %.0f Hz' %
      ((bink*freqs).sum()/bink.sum(), freqs[bink.argmax()]))
cframe = (stft(c).abs()**2).sum(0).numpy()
print('  frame loss vs frame clean energy: corr = %.3f (negative => silence dominates)' %
      np.corrcoef(frm, cframe)[0,1])

print('\n=== conditioning of the psycho-acoustic normal equations (L=32, 8 excerpts) ===')
Q = np.zeros((L,L)); eye = torch.eye(L)
for cc, yy in zip(ctr[:8], ytr[si][:8]):
    ct_ = torch.from_numpy(cc).float(); yt_ = torch.from_numpy(yy).float()
    with torch.no_grad():
        m = masking_threshold(ct_)
        S = stft(torch.stack([apply_fir_t(yt_, eye[k]) for k in range(L)]))/m
        Sf = S.reshape(L,-1)
        Q += torch.real(Sf @ Sf.conj().T).numpy().astype(np.float64)
ev = np.linalg.eigvalsh(Q)
print('  eigenvalue spread: %.3g .. %.3g   condition number %.3g' % (ev[0], ev[-1], ev[-1]/max(ev[0],1e-300)))
Rm = np.zeros((L,L))
for cc, yy in zip(ctr[:8], ytr[si][:8]):
    Y = design_matrix(yy, L); Rm += Y.T@Y
evm = np.linalg.eigvalsh(Rm)
print('  MSE problem condition number    %.3g' % (evm[-1]/evm[0]))
