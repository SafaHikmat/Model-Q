"""Stage21 - Paired cluster bootstrap: final model (Model-Q) vs previous model (Model-O), Test, original files.
Run in Python IDLE with F5 (CPU only, about 1 minute). No model, no GPU, no Test image is opened.
Reads only the saved per-image histograms of stage15 and stage67. Nothing is chosen here: each model keeps
its own frozen thresholds.

Per tampered image: difference = Model-Q - Model-O (macro F1 at frozen threshold, F1 at 0.5, exact pixel AP).
Bootstrap: 10,000 resamples, seed 2026, clustered by group (original photo) for CASIA v2 and IMD2020.
CASIA v1 has no group IDs, so it is resampled per image (v1 images can share source photos: state this).
A difference is "proven" when its whole 95% CI is above zero.

Put this file in   C:\\Users\\ASUS\\OneDrive\\Pictures\\IMD2020بري فاينل\\21_PAIRED_BOOTSTRAP\\21_PAIRED_BOOTSTRAP.py
Results are saved in the same folder: paired_bootstrap_results.csv and run_log.txt
"""
from pathlib import Path
import csv
import json
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
T15 = BASE / '15_Q95_TEST' / 'reports' / 'test15_FULL'
T67 = BASE / '08_JPEG_FINAL' / 'reports' / 'test67_FULL'
B, SEED = 10000, 2026


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def load(p):
    d = np.load(p)
    return {k: d[k] for k in d.files}


def f1(a, t):                       # same rule as stage67 pixel()
    k = int(round(t * 1000))
    tp = a['pos_hist'][:, k:].sum(1); fp = a['neg_hist'][:, k:].sum(1); gt = a['pos_hist'].sum(1)
    return 2 * tp / np.maximum(gt + tp + fp, 1)


def boot(diff, groups):
    rng = np.random.default_rng(SEED)
    ug, inv = np.unique(groups, return_inverse=True)
    gsum = np.bincount(inv, weights=diff); gcnt = np.bincount(inv)
    m = np.empty(B)
    for b in range(B):
        c = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))
        m[b] = (c * gsum).sum() / (c * gcnt).sum()
    return np.percentile(m, [2.5, 97.5]), float((m <= 0).mean())


def main():
    S = read_json(T15 / 'summary.json')['parts']
    thr_v1_old = read_json(T67 / 'v1' / 'summary.json')['results']['original']['thresholds']['threshold_primary']
    sets = {
        'CASIA v2': (T15 / 'new_orig_casia' / 'histograms.npz', T15 / 'old_orig_casia' / 'histograms.npz',
                     S['new_orig_casia']['thresholds']['threshold_primary'], S['old_orig_casia']['thresholds']['threshold_primary'], True),
        'IMD2020': (T15 / 'new_orig_imd' / 'histograms.npz', T15 / 'old_orig_imd' / 'histograms.npz',
                    S['new_orig_imd']['thresholds']['threshold_primary'], S['old_orig_imd']['thresholds']['threshold_primary'], True),
        'CASIA v1': (T15 / 'new_v1' / 'histograms.npz', T67 / 'v1' / 'original_histograms.npz',
                     S['new_v1']['thresholds']['threshold_primary'], thr_v1_old, False),
    }
    rows, log = [], []
    for ds, (fq, fo, tq, to, clustered) in sets.items():
        q, o = load(fq), load(fo)
        pos = {name: i for i, name in enumerate(o['name'])}
        idx = np.array([pos[x] for x in q['name']])          # match the two models image by image
        assert (o['labels'][idx] == q['labels']).all(), ds + ': labels differ'
        L = q['labels'] == 1
        grp = q['group'][L] if clustered else q['name'][L]
        for metric, vq, vo in (('F1 frozen thr', f1(q, tq), f1(o, to)[idx]),
                               ('F1 at 0.5', f1(q, 0.5), f1(o, 0.5)[idx]),
                               ('AP', q['exact_pixel_AP'], o['exact_pixel_AP'][idx])):
            d = (vq - vo)[L]
            ci, share = boot(d, grp)
            r = {'dataset': ds, 'metric': metric, 'tampered': int(L.sum()), 'groups': len(np.unique(grp)),
                 'model_O': round(vo[L].mean(), 4), 'model_Q': round(vq[L].mean(), 4), 'diff': round(d.mean(), 4),
                 'ci_low': round(ci[0], 4), 'ci_high': round(ci[1], 4), 'share_boot_le0': round(share, 4),
                 'proven': 'yes' if ci[0] > 0 else 'no',
                 'Q_better': int((d > 0.05).sum()), 'O_better': int((d < -0.05).sum()), 'similar': int((abs(d) <= 0.05).sum())}
            rows.append(r)
            line = (f"{ds:9s} {metric:14s} O {r['model_O']:.4f} Q {r['model_Q']:.4f} diff {r['diff']:+.4f} "
                    f"CI [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] proven {r['proven']}")
            print(line); log.append(line)
    with (HERE / 'paired_bootstrap_results.csv').open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (HERE / 'run_log.txt').write_text('\n'.join(log) + '\nSTATUS = STAGE21_PASSED\n', encoding='utf-8')
    print('STATUS = STAGE21_PASSED | results saved in', HERE)


if __name__ == '__main__':
    main()
