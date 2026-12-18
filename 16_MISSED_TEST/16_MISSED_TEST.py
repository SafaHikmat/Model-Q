"""Stage16 - How many Test images did the final model miss?
Reads ONLY the saved Test outputs of stage15 (histograms.npz + summary.json).
It does NOT load any model and does NOT open any Test image. Nothing is chosen here:
the thresholds are the frozen ones that stage15 already used.

Two kinds of "missed" tampered image:
  detection miss : detection probability < frozen detection threshold (the image is called authentic)
  zero overlap   : the mask has NO correct tampered pixel at the frozen primary pixel threshold
  both           : missed by detection AND zero overlap (fully missed)
Also: weak localization = pixel F1 < 0.5 at the primary threshold.

Run in Python IDLE with F5.
Put this file in  C:\\Users\\ASUS\\OneDrive\\Pictures\\IMD2020بري فاينل\\16_MISSED_TEST\\16_MISSED_TEST.py
Output:           16_MISSED_TEST\\reports\\  (summary table .txt + .csv, and a list of missed images per part)
"""
from pathlib import Path
import csv
import json
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
TEST = BASE / '15_Q95_TEST' / 'reports' / 'test15_FULL'
OUT = HERE / 'reports'

# final model only; add 'old_orig_casia', 'old_orig_imd' ... to compare with the old model
PARTS = ('new_orig_casia', 'new_orig_imd', 'new_q95_casia', 'new_q95_imd', 'new_v1')
AREA_BINS = [(0.00, 0.01, '<1%'), (0.01, 0.03, '1-3%'), (0.03, 0.10, '3-10%'), (0.10, 1.01, '>=10%')]


def analyse(part):
    folder = TEST / part
    s = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
    if s.get('status') != 'PART_PASSED':
        raise SystemExit(f'{part}: stage15 part did not pass')
    r = s['results']; th = r['thresholds']
    t_pix, t_det = th['threshold_primary'], th['detection_threshold']
    a = np.load(folder / 'histograms.npz', allow_pickle=False)
    lab = a['labels'] == 1
    pos, neg = a['pos_hist'], a['neg_hist']
    k = int(round(t_pix * 1000))                       # same rule as stage67 pixel()
    tp = pos[:, k:].sum(1); fp = neg[:, k:].sum(1); gt = pos.sum(1)
    f1 = 2 * tp / np.maximum(gt + tp + fp, 1)
    area = gt / np.maximum(pos.sum(1) + neg.sum(1), 1)
    det_miss = a['detection_probability'] < t_det
    zero = tp == 0

    # check: must match stage15 numbers exactly
    assert int((lab & zero).sum()) == r['zero_overlap'], f'{part}: zero-overlap mismatch'
    assert int((lab & det_miss).sum()) == r['detection_frozen']['Tp_missed'], f'{part}: detection mismatch'

    kinds = a['kind']
    rows = []
    def count(sel, name):
        n = int((lab & sel).sum())
        rows.append({'part': part, 'group': name, 'tampered': n,
                     'det_missed': int((lab & sel & det_miss).sum()),
                     'zero_overlap': int((lab & sel & zero).sum()),
                     'both_missed': int((lab & sel & det_miss & zero).sum()),
                     'F1_below_0.5': int((lab & sel & (f1 < 0.5)).sum())})
    count(np.ones_like(lab), 'ALL')
    for kd in sorted(set(kinds[lab])):
        if kd:
            count(kinds == kd, 'type: ' + kd)
    for lo, hi, nm in AREA_BINS:
        count((area >= lo) & (area < hi), 'area ' + nm)

    missed = []
    for i in np.where(lab & (det_miss | zero))[0]:
        missed.append({'name': a['name'][i], 'type': kinds[i], 'area_%': round(100 * area[i], 3),
                       'pixel_F1': round(float(f1[i]), 4), 'det_prob': round(float(a['detection_probability'][i]), 4),
                       'det_missed': bool(det_miss[i]), 'zero_overlap': bool(zero[i])})
    missed.sort(key=lambda d: d['area_%'])
    return rows, missed, t_pix, t_det


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows, lines = [], []
    for part in PARTS:
        rows, missed, t_pix, t_det = analyse(part)
        all_rows += rows
        lines.append(f'\n=== {part}   (pixel thr {t_pix}, detection thr {t_det})')
        lines.append(f'{"group":22s}{"Tp":>6s}{"det_miss":>10s}{"zero":>7s}{"both":>7s}{"F1<0.5":>8s}')
        for r in rows:
            if r['tampered']:
                lines.append(f'{r["group"]:22s}{r["tampered"]:6d}{r["det_missed"]:10d}{r["zero_overlap"]:7d}'
                             f'{r["both_missed"]:7d}{r["F1_below_0.5"]:8d}')
        with open(OUT / f'missed_{part}.csv', 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=list(missed[0].keys()) if missed else ['name'])
            w.writeheader(); w.writerows(missed)
    with open(OUT / 'missed_summary.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys())); w.writeheader(); w.writerows(all_rows)
    text = '\n'.join(lines)
    (OUT / 'missed_summary.txt').write_text(text, encoding='utf-8')
    print(text)
    print('\nAll counts match stage15 (zero-overlap and detection misses). Saved in', OUT)


if __name__ == '__main__':
    main()
