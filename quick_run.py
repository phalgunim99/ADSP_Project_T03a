#!/usr/bin/env python3
"""
quick_run.py -- fast reproduction of the verification check for topic T03a.

    python quick_run.py

Runs end to end from a clean checkout: fetches the speech it needs, rebuilds the
fixed speaker-disjoint split, computes the closed-form Wiener filter and the
gradient-trained MSE filter, and prints the verification check against its
0.1 dB threshold. Also prints the headline degeneracy result.

The full study is run_all.py (~70 min); this is the short path (~5 min).
"""
import os, sys, time, subprocess
import numpy as np

T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

PAC = os.path.join(HERE, 'psylib')
MSSNSD = os.environ.get('MSSNSD_DIR', os.path.join(HERE, 'MS-SNSD'))
TRAIN_SPK = ['p264', 'p247', 'p263', 'p283']
TEST_SPK = ['p360', 'p347', 'p334', 'p314', 'p339', 'p310']


def log(msg):
    print(f'[{time.time()-T0:6.1f}s] {msg}', flush=True)


# ------------------------------------------------- 0. the provided loss module
def fetch_loss_module():
    """psylib/ holds the TU Ilmenau psycho-acoustic loss (not vendored in this repo)."""
    if os.path.exists(os.path.join(PAC, 'psyacloss_torch.py')):
        log('psycho-acoustic loss module already present')
        return
    os.makedirs(PAC, exist_ok=True)
    tmp = os.path.join(HERE, '_pac_tmp')
    if not os.path.isdir(tmp):
        log('cloning TUIlmenauAMS/Python-Audio-Coder...')
        subprocess.run(['git', 'clone', '-q', '--depth', '1',
                        'https://github.com/TUIlmenauAMS/Python-Audio-Coder.git', tmp],
                       check=True)
    import shutil
    shutil.copy(os.path.join(tmp, 'psyacloss_torch.py'), PAC)
    shutil.copy(os.path.join(tmp, 'PythonPsychoacoustics', 'psyacmodel_torch.py'), PAC)
    log('psycho-acoustic loss module ready')


# ---------------------------------------------------------------- 1. speech
def fetch_speech():
    """Blob-less clone of MS-SNSD, then check out only the speakers we use."""
    src = os.path.join(MSSNSD, 'clean_train')
    if os.path.isdir(src) and len(os.listdir(src)) >= 250:
        log(f'speech already present ({len(os.listdir(src))} files)')
        return
    if not os.path.isdir(os.path.join(MSSNSD, '.git')):
        log('cloning MS-SNSD (metadata only)...')
        subprocess.run(['git', 'clone', '-q', '--depth', '1', '--filter=blob:none',
                        '--no-checkout',
                        'https://github.com/microsoft/MS-SNSD.git', MSSNSD], check=True)
    log('checking out the speakers used by the fixed split...')
    listing = subprocess.run(['git', 'ls-tree', '-r', '--name-only', 'HEAD'],
                             cwd=MSSNSD, capture_output=True, text=True).stdout.split('\n')
    paths = []
    for s in TRAIN_SPK:
        paths += sorted(p for p in listing if p.startswith(f'clean_train/{s}_'))[:60]
    for s in TEST_SPK:
        paths += sorted(p for p in listing if p.startswith(f'clean_train/{s}_'))[:12]
    for i in range(0, len(paths), 100):
        subprocess.run(['git', 'checkout', 'HEAD', '--'] + paths[i:i + 100],
                       cwd=MSSNSD, check=True)
    log(f'{len(os.listdir(src))} speech files ready')


def main():
    fetch_loss_module()
    fetch_speech()

    os.environ.setdefault('MSSNSD_DIR', MSSNSD)
    import build_data
    build_data.SRC = os.path.join(MSSNSD, 'clean_train')
    data_npz = os.path.join(HERE, 'data', 'dataset_3a.npz')
    if not os.path.exists(data_npz):
        log('building the fixed dataset (seeded)...')
        build_data.main()
    else:
        log('dataset_3a.npz already present')

    from common import apply_fir_np, si_sdr, percloss_ref, SNRS
    from filters import wiener_normal_equations, train_gd
    import torch

    d = np.load(data_npz)
    ctr, ytr, cte, yte = d['train_clean'], d['train_noisy'], d['test_clean'], d['test_noisy']
    log(f'train {ctr.shape}, held-out {cte.shape} (speaker-disjoint)')

    L = 32
    def mse_db(h, si):
        return float(np.mean([10 * np.log10(np.mean(
            (cte[i] - apply_fir_np(yte[si, i], h)) ** 2) + 1e-30) for i in range(len(cte))]))

    print('\n' + '=' * 72)
    print('VERIFICATION CHECK  (topic T03a)')
    print('  gradient-trained MSE filter vs closed-form Wiener, held-out MSE')
    print('  PASS THRESHOLD: 0.1 dB')
    print('=' * 72)
    print(f'{"L":>3s} {"SNR":>5s} {"Wiener (dB)":>13s} {"GD-MSE (dB)":>13s} '
          f'{"|difference|":>14s} {"verdict":>9s}')
    worst, ok = 0.0, True
    for si, snr in enumerate(SNRS):
        hw = wiener_normal_equations(ctr, ytr[si], L)
        hg, _ = train_gd(ctr, ytr[si], L, 'mse', steps=1200, lr=1e-2)
        a, b = mse_db(hw, si), mse_db(hg, si)
        diff = abs(b - a)
        worst = max(worst, diff)
        ok &= diff < 0.1
        print(f'{L:3d} {snr:5.0f} {a:13.4f} {b:13.4f} {diff:14.2e} '
              f'{"PASS" if diff < 0.1 else "FAIL":>9s}')
    print('-' * 72)
    print(f'RESULT: worst case {worst:.2e} dB  vs threshold 0.1 dB  ->  '
          f'{"PASS" if ok else "FAIL"}')
    print('=' * 72)

    # headline finding: the provided loss is minimised by near-silence
    si = 1
    hw = wiener_normal_equations(ctr, ytr[si], L)
    def pl(sig_fn, n=12):
        return float(np.mean([float(percloss_ref(
            torch.from_numpy(cte[i]).float(),
            torch.from_numpy(np.asarray(sig_fn(i), float)).float())) for i in range(n)]))
    print('\nHeadline result -- psycho-acoustic loss at 5 dB (lower = better):')
    print(f'  pass the noisy signal through : {pl(lambda i: yte[si, i]):11.2f}')
    print(f'  Wiener filter                 : {pl(lambda i: apply_fir_np(yte[si, i], hw)):11.2f}')
    print(f'  MUTE EVERYTHING (h = 0)       : {pl(lambda i: np.zeros_like(cte[i])):11.2f}  <-- !')
    print('  The loss is minimised by outputting almost nothing; see README.\n')

    log(f'quick run finished in {time.time()-T0:.1f} s')


if __name__ == '__main__':
    main()
