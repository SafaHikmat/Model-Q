"""Stage27 - Fig. 3 of paper 2: localization maps of Model-O and Model-Q on CASIA v2 Test images.
Run in Python IDLE with F5 (GPU, about 5-10 min). Run it ONLY when nothing else uses the GPU.
Nothing is chosen by looking at results; the examples follow a fixed rule (predeclared):
  - pool A: the tampered CASIA v2 Test images that Model-O detected on the original file (at least one correct pixel)
            but missed on the re-saved Q95 file (stage15 test15_FULL, frozen thresholds) -> 2 random images
  - pool B: all other tampered CASIA v2 Test images -> 2 random images
  - random generator numpy default_rng(2026); pool lists sorted by file name before drawing
Columns: image | ground truth | Model-O, original file | Model-O, re-saved Q95 file | Model-Q, re-saved Q95 file
Maps: the frozen ensembles of stage15 (Model-O 24 passes, Model-Q 12 passes), binary at each model's frozen CASIA
threshold; the F1 of each map is printed under it (same F1 rule as stage67).
The maps are saved first (fig3_maps.npz); if that file exists the figure is redrawn without the GPU.
Put this file in   C:\\Users\\ASUS\\OneDrive\\Pictures\\IMD2020بري فاينل\\27_FIG3_EXAMPLES\\27_FIG3_EXAMPLES.py
Output in the same folder: fig3_examples.png, fig3_maps.npz, fig3_selection.json, run_log.txt
"""
from datetime import datetime
from pathlib import Path
import gc
import importlib.util
import json
import sys
import traceback
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
T15 = BASE / '15_Q95_TEST' / 'reports' / 'test15_FULL'


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    return m


S15 = module_at('stage15_for27', BASE / '15_Q95_TEST' / '15_TEST_Q95.py')     # its main() is not run
S67, E, T03 = S15.S67, S15.E, S15.T03
require, read_json = E.require, S15.read_json
MAPS = HERE / 'fig3_maps.npz'


def zero_set(part):
    d = np.load(T15 / part / 'histograms.npz')
    t = read_json(T15 / part / 'summary.json')['results']['thresholds']['threshold_primary']
    tp = d['pos_hist'][:, int(round(t * 1000)):].sum(1); L = d['labels'] == 1
    return set(d['name'][L & (tp == 0)].tolist()), sorted(d['name'][L].tolist())


def select(log):
    zo, tampered = zero_set('old_orig_casia'); zq, _ = zero_set('old_q95_casia')
    pool_a = sorted(zq - zo); pool_b = sorted(set(tampered) - set(pool_a))
    rng = np.random.default_rng(2026)
    a = [pool_a[i] for i in rng.choice(len(pool_a), 2, replace=False)]
    b = [pool_b[i] for i in rng.choice(len(pool_b), 2, replace=False)]
    log(f'Pool A (Model-O lost after re-save): {len(pool_a)} | pool B: {len(pool_b)}')
    log('Picked A:', a); log('Picked B:', b)
    E.atomic_json(HERE / 'fig3_selection.json', {'pool_A_size': len(pool_a), 'pool_B_size': len(pool_b), 'seed': 2026,
                                                 'picked_A': a, 'picked_B': b})
    return a + b


def compute(names, log):
    import cv2, torch, torchvision
    from torch import nn
    T03.verify_recipe()
    _, new_choice = S15.frozen('new'); _, old_choice = S15.frozen('old')
    thr = {'old': old_choice['frozen_per_dataset']['CASIA']['threshold_primary'],
           'new': new_choice['frozen_per_dataset']['CASIA']['threshold_primary']}
    rows = {}
    for version in ('original', 'q95'):
        all_rows = {r['name']: r for r in S15.test_rows('CASIA', version)}
        rows[version] = [all_rows[n] for n in names]
    srm, recipe, tools = T03.load_casia_modules()
    device = E.setup_cuda(torch, 2026)
    out = {'names': np.array(names), 'thr_old': thr['old'], 'thr_new': thr['new']}
    for kind, choice, versions in (('old', old_choice, ('original', 'q95')), ('new', new_choice, ('q95',))):
        models = S15.load_models(kind, choice, torch, torchvision, nn, srm, log, device)
        for version in versions:
            guard = S15.TestGuard(S15.Q.DATA_ROOT, rows[version])
            for i, row in enumerate(rows[version]):
                rgb, mask = E.load_pair(row, guard)
                lg, _ = S15.ensemble(models, rgb, device, torch)
                out[f'{kind}_{version}_{i}'] = (1 / (1 + np.exp(-lg))).astype(np.float16)
                if kind == 'old' and version == 'original':
                    out[f'rgb_{i}'] = rgb; out[f'gt_{i}'] = (mask > 0).astype(np.uint8)
                log(f'  {kind} {version} {row["name"]} done')
            require(not guard.blocked, 'Unexpected read attempt')
        del models; gc.collect(); torch.cuda.empty_cache()
    np.savez_compressed(MAPS, **out)
    log('Maps saved:', MAPS.name)


def f1(pred, gt):
    tp = int((pred & gt).sum()); return 2 * tp / max(int(gt.sum()) + int(pred.sum()), 1)


def draw(log):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = np.load(MAPS)
    n = len(d['names'])
    plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'savefig.dpi': 400})
    heads = ['Image', 'Ground truth', 'Model-O\noriginal file', 'Model-O\nre-saved (Q95)', 'Model-Q\nre-saved (Q95)']
    ratios = [d[f'gt_{i}'].shape[0] / d[f'gt_{i}'].shape[1] for i in range(n)]   # each row as tall as its image
    W, left, gap, top, label_h = 7.2, 0.32, 0.04, 0.42, 0.20
    col_w = (W - left - 4 * gap) / 5
    H = top + sum(r * col_w + label_h for r in ratios) + 0.05
    fig = plt.figure(figsize=(W, H))
    y = H - top
    for i in range(n):
        gt = d[f'gt_{i}'] > 0
        panels = [(d[f'rgb_{i}'], None), (gt, None)]
        for key, t in (('old_original', d['thr_old']), ('old_q95', d['thr_old']), ('new_q95', d['thr_new'])):
            pred = d[f'{key}_{i}'].astype(np.float32) >= t
            panels.append((pred, f'F1 = {f1(pred, gt):.2f}'))
        h = ratios[i] * col_w; y -= h
        for j, (img, label) in enumerate(panels):
            ax = fig.add_axes([(left + j * (col_w + gap)) / W, y / H, col_w / W, h / H])
            if j == 0:
                ax.imshow(img, interpolation='nearest', aspect='auto')
            else:
                ax.imshow(img, cmap='gray', vmin=0, vmax=1, interpolation='nearest', aspect='auto')
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.4); s.set_color('0.5')
            if i == 0:
                ax.set_title(heads[j], fontsize=8, pad=3)
            if label:
                ax.set_xlabel(label, fontsize=7, labelpad=1.5)
            if j == 0:
                ax.set_ylabel(('A' if i < 2 else 'B') + str(i % 2 + 1), fontsize=8, rotation=0, labelpad=9, va='center')
        y -= label_h
    out = HERE / 'fig3_examples.png'
    fig.savefig(out); plt.close(fig)
    log('Figure saved:', out.name)


def main():
    log = E.Logger(HERE / 'run_log.txt')
    log('STAGE27 FIG3 |', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    try:
        names = select(log)
        if MAPS.is_file():
            require(list(np.load(MAPS)['names']) == names, 'fig3_maps.npz is for other images: delete it and run again')
            log('Maps found - redrawing the figure only (no GPU).')
        else:
            compute(names, log)
        draw(log)
        log('STATUS = STAGE27_PASSED | send fig3_examples.png')
    except BaseException as error:
        log('STATUS = STAGE27_FAILED |', error); log(traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
