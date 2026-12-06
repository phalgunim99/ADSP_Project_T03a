"""Filter estimation: closed-form Wiener, Wiener-Hopf form, and gradient descent
on MSE / on the psycho-acoustic loss."""
import os, sys, time
import numpy as np, torch
from scipy.linalg import toeplitz, solve

sys.path.insert(0, os.path.dirname(__file__))
from common import (FS, NFFT, HOP, stft, masking_threshold, percloss_cached,
                    apply_fir_t, apply_fir_np, design_matrix)


# ------------------------------------------------- closed form (normal equations)
def wiener_normal_equations(clean, noisy, L, ridge=1e-9):
    """h = (A^T A)^-1 A^T x accumulated over all training excerpts (Ch 12.2)."""
    R = np.zeros((L, L))
    p = np.zeros(L)
    for c, y in zip(clean, noisy):
        Y = design_matrix(y, L)
        R += Y.T @ Y
        p += Y.T @ c
    R += ridge * np.trace(R) / L * np.eye(L)
    return solve(R, p, assume_a='pos')


def wiener_hopf(clean, noisy, L):
    """Same filter from the statistical form h = R_yy^-1 r_xy (Yule-Walker /
    Wiener-Hopf), using correlation estimates instead of the design matrix."""
    d = L // 2
    ryy = np.zeros(L)
    rxy = np.zeros(L)
    for c, y in zip(clean, noisy):
        N = len(y)
        for m in range(L):
            ryy[m] += np.dot(y[:N - m], y[m:])
        # r_xy(m) = sum_n y[n+m] x[n];  p[k] = r_xy(d-k), d-k in [-(L-1-d), d]
        for k in range(L):
            m = d - k
            if m >= 0:
                rxy[k] += np.dot(y[m:], c[:N - m])
            else:
                rxy[k] += np.dot(y[:N + m], c[-m:])
    return solve(toeplitz(ryy), rxy, assume_a='pos')


# ------------------------------------------------------------- gradient descent
def train_gd(clean, noisy, L, loss='mse', steps=1500, lr=1e-2, verbose=False,
             mT_override=None, log_every=0):
    """Optimise the same FIR by Adam. loss in {'mse', 'psy'}."""
    ct = torch.from_numpy(np.asarray(clean)).float()
    yt = torch.from_numpy(np.asarray(noisy)).float()

    if loss == 'psy':
        with torch.no_grad():
            C = stft(ct)                                     # [B,F,T]
            if mT_override is not None:
                mT = mT_override
            else:
                mT = torch.stack([masking_threshold(ct[i]) for i in range(ct.shape[0])])

    h = torch.zeros(L, requires_grad=True)
    with torch.no_grad():
        h[L // 2] = 1.0                                      # start at pass-through
    opt = torch.optim.Adam([h], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 1e-3)

    hist = []
    for s in range(steps):
        opt.zero_grad()
        out = apply_fir_t(yt, h)
        if loss == 'mse':
            val = torch.mean((out - ct) ** 2)
        else:
            val = percloss_cached(C, out, mT)
        val.backward()
        opt.step()
        sched.step()
        if log_every and s % log_every == 0:
            hist.append((s, float(val)))
        if verbose and s % 300 == 0:
            print(f'    step {s:5d}  {loss} = {float(val):.6g}')
    return h.detach().numpy().astype(np.float64), hist


# ------------------------------- closed form of the psycho-acoustic optimum
def psy_closed_form(clean, noisy, L):
    """The psycho-acoustic loss is a weighted MSE in the STFT domain with the
    fixed weight 1/mT^2 (mT depends on the clean reference only).  The STFT and
    the FIR are both linear in h, so the loss is a convex quadratic in h and has
    a closed-form minimiser -- used here to check that GD really converged."""
    Q = np.zeros((L, L))
    cvec = np.zeros(L)
    eye = torch.eye(L)
    for c, y in zip(clean, noisy):
        ct = torch.from_numpy(c).float()
        yt = torch.from_numpy(y).float()
        with torch.no_grad():
            mT = masking_threshold(ct)                        # [F,T]
            X = stft(ct) / mT
            basis = torch.stack([apply_fir_t(yt, eye[k]) for k in range(L)])
            S = stft(basis) / mT                              # [L,F,T]
            Sf = S.reshape(L, -1)
            Xf = X.reshape(-1)
            Q += torch.real(Sf @ Sf.conj().T).numpy().astype(np.float64)
            cvec += torch.real(Sf @ Xf.conj()).numpy().astype(np.float64)
    Q += 1e-9 * np.trace(Q) / L * np.eye(L)
    return solve(Q, cvec, assume_a='pos')
