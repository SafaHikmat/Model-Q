"""Stage26 - Model-Q vs TruFor vs CAT-Net on CASIA v1.0 (original files, JPEG Q100 4:4:4, JPEG Q100 4:2:0).
Run in Python IDLE with F5 (CPU only, about 1-2 minutes). No model, no GPU, no image is opened.
Reads only saved per-image histograms (same stage67 Collector format for all three methods):
  Model-Q : 15_Q95_TEST\\reports\\test15_FULL\\new_v1  and  20_V1_JPEG\\reports\\test20b_FULL\\Q100_444 / Q100_420
  TruFor  : 24_TRUFOR_V1\\reports\\test24_FULL\\original / Q100_444 / Q100_420
  CAT-Net : 25_CATNET_V1\\reports\\test25_FULL\\original / Q100_444 / Q100_420
Fixed before running (nothing is chosen here):
  - all methods at the same fixed threshold 0.5 (the published methods have no thresholds from our validation data),
    plus pixel AP (no threshold) and detection AUC
  - per tampered image: macro F1 at 0.5 and exact pixel AP; pooled F1 at 0.5 over all tampered pixels
  - paired bootstrap per image (CASIA v1 has no group IDs; v1 images can share source photos: state this),
    10,000 resamples, seed 2026, 95% percentile CI
  - comparisons: (1) Model-Q minus each published method, per condition;
                 (2) per method, original minus Q100 4:4:4 (re-save), and Q100 4:4:4 minus Q100 4:2:0 (chroma)
Put this file in   C:\\Users\\ASUS\\OneDrive\\Pictures\\IMD2020بري فاينل\\26_COMPARE_METHODS\\26_COMPARE_METHODS.py
Results are saved in the same folder: methods_table.csv, methods_bootstrap.csv, run_log.txt
"""
from pathlib import Path
import csv
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
B, SEED = 10000, 2026
CONDS = ('original', 'Q100_444', 'Q100_420')
FILES = {
    'Model-Q': {'original': BASE / '15_Q95_TEST' / 'reports' / 'test15_FULL' / 'new_v1',
                'Q100_444': BASE / '20_V1_JPEG' / 'reports' / 'test20b_FULL' / 'Q100_444',
                'Q100_420': BASE / '20_V1_JPEG' / 'reports' / 'test20b_FULL' / 'Q100_420'},
    'TruFor': {c: BASE / '24_TRUFOR_V1' / 'reports' / 'test24_FULL' / c for c in CONDS},
    'CAT-Net': {c: BASE / '25_CATNET_V1' / 'reports' / 'test25_FULL' / c for c in CONDS},
}


def load(folder):
    d = np.load(folder / 'histograms.npz')
    return {k: d[k] for k in d.files}


def auc(scores, y):                                   # same rank AUC as stage67
    order = np.argsort(scores, kind='mergesort'); s = scores[order]; ranks = np.empty(len(s)); i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]: j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    n1 = y.sum(); n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot(diff):
    rng = np.random.default_rng(SEED); n = len(diff); m = np.empty(B)
    for b in range(B):
        m[b] = diff[rng.integers(0, n, n)].mean()
    return np.percentile(m, [2.5, 97.5])


def main():
    log = []

    def say(line=''):
        print(line); log.append(line)

    data, ref = {}, None
    for meth, conds in FILES.items():
        for c, folder in conds.items():
            a = load(folder)
            if ref is None:
                ref = a['name']
            pos = {n: i for i, n in enumerate(a['name'])}
            assert len(pos) == len(ref) and set(pos) == set(ref), f'{meth} {c}: different image list'
            idx = np.array([pos[n] for n in ref])
            data[(meth, c)] = {k: v[idx] for k, v in a.items()}
    labels = data[('Model-Q', 'original')]['labels']
    for key, a in data.items():
        assert (a['labels'] == labels).all(), f'{key}: labels differ'
    L = labels == 1
    say(f'CASIA v1: {len(labels)} images, {int(L.sum())} tampered, {int((~L).sum())} authentic')

    k = 500                                          # threshold 0.5 -> bin 500 (stage67 rule)
    per_image, rows = {}, []
    for (meth, c), a in data.items():
        pos, neg = a['pos_hist'], a['neg_hist']
        tp = pos[:, k:].sum(1); fp = neg[:, k:].sum(1); gt = pos.sum(1)
        f1 = 2 * tp / np.maximum(gt + tp + fp, 1)
        per_image[(meth, c)] = {'F1 at 0.5': f1, 'AP': a['exact_pixel_AP']}
        rows.append({'method': meth, 'condition': c,
                     'pooled_f1_0.5': round(float(2 * tp[L].sum() / (gt[L].sum() + tp[L].sum() + fp[L].sum())), 4),
                     'macro_f1_0.5': round(float(f1[L].mean()), 4), 'macro_AP': round(float(a['exact_pixel_AP'][L].mean()), 4),
                     'detection_AUC': round(auc(a['detection_probability'], L.astype(int)), 4),
                     'zero_overlap_0.5': int((L & (tp == 0)).sum())})
    say('\nmethod   condition  pooled F1@.5  macro F1@.5  AP      AUC     zero@.5')
    for r in rows:
        say(f"{r['method']:8s} {r['condition']:9s}  {r['pooled_f1_0.5']:.4f}        {r['macro_f1_0.5']:.4f}       "
            f"{r['macro_AP']:.4f}  {r['detection_AUC']:.4f}  {r['zero_overlap_0.5']}")

    brows = []

    def compare(kind, label, x, y, cond):
        for metric in ('F1 at 0.5', 'AP'):
            d = (per_image[x][metric] - per_image[y][metric])[L]; ci = boot(d)
            brows.append({'comparison': kind, 'what': label, 'condition': cond, 'metric': metric,
                          'mean_first': round(float(per_image[x][metric][L].mean()), 4),
                          'mean_second': round(float(per_image[y][metric][L].mean()), 4),
                          'diff': round(float(d.mean()), 4), 'ci_low': round(float(ci[0]), 4), 'ci_high': round(float(ci[1]), 4),
                          'significant': 'yes' if ci[0] > 0 or ci[1] < 0 else 'no'})

    for c in CONDS:
        for meth in ('TruFor', 'CAT-Net'):
            compare('method', f'Model-Q minus {meth}', ('Model-Q', c), (meth, c), c)
    for meth in FILES:
        compare('re-save', f'{meth}: original minus Q100 4:4:4', (meth, 'original'), (meth, 'Q100_444'), '-')
        compare('chroma', f'{meth}: Q100 4:4:4 minus Q100 4:2:0', (meth, 'Q100_444'), (meth, 'Q100_420'), '-')
    say('\nPaired bootstrap per image (10,000 resamples, seed 2026), tampered images only:')
    for r in brows:
        say(f"  {r['what']:38s} {r['condition']:9s} {r['metric']:9s} {r['mean_first']:.4f} vs {r['mean_second']:.4f} "
            f"diff {r['diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] {r['significant']}")

    for name, table in (('methods_table.csv', rows), ('methods_bootstrap.csv', brows)):
        with (HERE / name).open('w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    say('STATUS = STAGE26_PASSED | results saved in ' + str(HERE))
    (HERE / 'run_log.txt').write_text('\n'.join(log) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
