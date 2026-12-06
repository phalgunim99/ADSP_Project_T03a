"""
Build the 3a dataset: clean speech excerpts + white noise at 0/5/10 dB.

Speech: MS-SNSD clean_train (VCTK).  The split is speaker-disjoint:
    train    p264 p247 p263 p283
    held-out p360 p347 p334 p314 p339 p310
Everything is seeded, so the splits and the noise realisations are fixed.
"""
import os, sys, json
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(__file__))
from common import FS, INT16, SNRS, mix_at_snr

_HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get('MSSNSD_DIR', os.path.join(_HERE, 'MS-SNSD')) + '/clean_train'
OUT = os.path.join(_HERE, 'data')
os.makedirs(OUT, exist_ok=True)

TRAIN_SPK = ['p264', 'p247', 'p263', 'p283']
TEST_SPK = ['p360', 'p347', 'p334', 'p314', 'p339', 'p310']
EXC_SEC = 2.0
EXC_LEN = int(EXC_SEC * FS)
N_TRAIN = 48          # training excerpts (12 per train speaker)
N_TEST = 30           # held-out excerpts (5 per held-out speaker)  >= 20 required
LEVEL_DBFS = -26.0    # per-excerpt RMS level on the int16 scale
TARGET_RMS = 10 ** (LEVEL_DBFS / 20) * INT16


def active_stream(speaker, max_files=60):
    """Concatenate a speaker's utterances, keeping only speech-active parts."""
    files = sorted(f for f in os.listdir(SRC) if f.startswith(speaker + '_'))[:max_files]
    chunks = []
    for f in files:
        x, fs = sf.read(os.path.join(SRC, f))
        assert fs == FS, (f, fs)
        x = np.asarray(x, dtype=np.float64)
        if x.ndim > 1:
            x = x.mean(1)
        # drop silence: keep 20 ms frames above -45 dB relative to the file peak
        fr = 320
        nfr = len(x) // fr
        if nfr == 0:
            continue
        fx = x[:nfr * fr].reshape(nfr, fr)
        e = np.sqrt((fx ** 2).mean(1) + 1e-20)
        keep = e > (10 ** (-45 / 20) * e.max())
        if keep.sum() == 0:
            continue
        chunks.append(fx[keep].reshape(-1))
    return np.concatenate(chunks) if chunks else np.zeros(0)


def make_excerpts(speakers, n_per_spk, tag):
    out, meta = [], []
    for spk in speakers:
        s = active_stream(spk)
        usable = len(s) // EXC_LEN
        if usable < n_per_spk:
            raise RuntimeError(f'{spk}: only {usable} excerpts available')
        # skip the first excerpt (often a breath/onset), then take n_per_spk
        for i in range(n_per_spk):
            seg = s[(i + 1) * EXC_LEN:(i + 2) * EXC_LEN].copy()
            seg -= seg.mean()
            seg *= TARGET_RMS / np.sqrt((seg ** 2).mean() + 1e-20)
            peak = np.abs(seg).max()
            if peak > 0.95 * INT16:          # safety, should not trigger
                seg *= 0.95 * INT16 / peak
            out.append(seg)
            meta.append(dict(split=tag, speaker=spk, idx=i))
    return np.stack(out), meta


def main():
    train, mtr = make_excerpts(TRAIN_SPK, N_TRAIN // len(TRAIN_SPK), 'train')
    test, mte = make_excerpts(TEST_SPK, N_TEST // len(TEST_SPK), 'test')
    print('train excerpts', train.shape, 'test excerpts', test.shape)

    data = {'fs': FS, 'snrs': np.array(SNRS)}
    for tag, clean, meta in (('train', train, mtr), ('test', test, mte)):
        data[f'{tag}_clean'] = clean
        noisy = np.zeros((len(SNRS),) + clean.shape)
        for si, snr in enumerate(SNRS):
            for i in range(clean.shape[0]):
                # deterministic, distinct seed per (split, snr, excerpt)
                seed = (0 if tag == 'train' else 1) * 100000 + si * 1000 + i
                rng = np.random.default_rng(seed)
                noisy[si, i], _ = mix_at_snr(clean[i], snr, rng)
        data[f'{tag}_noisy'] = noisy
        json.dump(meta, open(f'{OUT}/{tag}_meta.json', 'w'), indent=1)

    np.savez_compressed(f'{OUT}/dataset_3a.npz', **data)

    # report realised SNRs
    for tag in ('train', 'test'):
        c, n = data[f'{tag}_clean'], data[f'{tag}_noisy']
        for si, snr in enumerate(SNRS):
            e = n[si] - c
            got = 10 * np.log10((c ** 2).mean() / (e ** 2).mean())
            print(f'{tag} target {snr:4.1f} dB -> realised {got:6.3f} dB')
    print('clean RMS dBFS', 20 * np.log10(np.sqrt((data["test_clean"] ** 2).mean()) / INT16))
    print('saved', f'{OUT}/dataset_3a.npz')


if __name__ == '__main__':
    main()
