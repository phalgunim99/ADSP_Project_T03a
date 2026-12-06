"""Does a frequency weighting change the optimal filter?  Only through the FIR
length constraint -- so the psy/MSE gap must shrink as L grows."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from run_all import build_grams, solve_mu, train_distortion_db, match_mu

d = np.load('data/dataset_3a.npz')
ctr, ytr = d['train_clean'][:16], d['train_noisy'][:, :16]
si = 1
print(f'{"L":>5s} {"mu*":>10s} {"|dh|/|h|":>10s} {"|dH|/|H|":>10s} {"max |dH| dB":>12s}')
for L in (8, 16, 32, 64, 128, 256):
    G = build_grams(ctr, ytr[si], L, kinds=('mse', 'psy'))
    hw = solve_mu(G['mse'], 1.0, L)
    dW = train_distortion_db(hw, ctr)
    mu, hp = match_mu(G['psy'], L, ctr, dW)
    w = np.linspace(0, np.pi, 1024)
    E = np.exp(-1j * np.outer(w, np.arange(L)))
    Hw, Hp = np.abs(E @ hw), np.abs(E @ hp)
    sel = Hw > 1e-3
    print(f'{L:5d} {mu:10.3g} {np.linalg.norm(hp-hw)/np.linalg.norm(hw):10.4f} '
          f'{np.linalg.norm(Hp-Hw)/np.linalg.norm(Hw):10.4f} '
          f'{np.max(np.abs(20*np.log10(Hp[sel]/Hw[sel]))):12.2f}', flush=True)
