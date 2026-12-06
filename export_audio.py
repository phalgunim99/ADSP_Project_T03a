import os, sys, numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(__file__))
from common import *

R = '/home/claude/work/proj/results'
AUD = '/home/claude/work/proj/audio'
os.makedirs(AUD, exist_ok=True)
F = np.load(f'{R}/filters.npz')
d = np.load('/home/claude/work/proj/data/dataset_3a.npz')
cte, yte = d['test_clean'], d['test_noisy']
meta = __import__('json').load(open('/home/claude/work/proj/data/test_meta.json'))
SNRS_ = [0, 5, 10]

def w(name, x):
    sf.write(f'{AUD}/{name}.wav', np.clip(x / INT16, -1, 1), FS, subtype='PCM_16')

for i in (0, 11):
    spk = meta[i]['speaker']
    w(f'ex{i}_{spk}_clean', cte[i])
    for snr in (0, 5):
        si = SNRS_.index(snr)
        w(f'ex{i}_{spk}_{snr}dB_0noisy', yte[si, i])
        for m, lab in (('wiener_ne', '1wiener'), ('psy_matched', '2psy_matched'), ('psy_mu1', '3psy_asprovided')):
            w(f'ex{i}_{spk}_{snr}dB_{lab}', apply_fir_np(yte[si, i], F[f'L32_snr{snr}_{m}']))
print('wrote', len(os.listdir(AUD)), 'files to', AUD)
for f in sorted(os.listdir(AUD)):
    print(' ', f)
