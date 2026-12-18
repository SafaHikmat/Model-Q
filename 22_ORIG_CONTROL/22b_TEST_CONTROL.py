"""Stage22b - ONE-TIME Test of the control run: Control-O vs single Model-Q (same recipe, seed and architecture).
Run in Python IDLE with F5.   MODE = 'SMOKE' (a few images per part)  ->  MODE = 'FULL' (about 1 h).
Run it ONLY when nothing else uses the GPU. A part that already passed is skipped, so after a crash press F5 again.

Question: is the gain of Model-Q caused by the training files (original vs re-saved JPEG Q95 4:4:4), and not by
anything else? The two runs differ ONLY in the training/validation files:
  Control-O : 22_ORIG_CONTROL\\checkpoints\\orig_r34_seed2026_FULL100\\best_checkpoint.pt  (original files)
  Single-Q  : 10_Q95_TRAIN\\checkpoints\\q95_r34_seed2026_FULL100\\best_checkpoint.pt     (re-saved Q95 files)
  Same ResNet34 + SRM model, recipe (TRAIN_Q95 / imd_engine), seed 2026, epochs 100 / min 40 / patience 15.

Everything is fixed BEFORE this program; nothing is chosen here (predeclared):
  - each checkpoint must match the SHA256 and epoch in its own freeze_policy.json
  - thresholds: each model's own frozen single-model thresholds from freeze_policy.json (chosen on its validation
    set, with no TTA), CASIA thresholds also used for CASIA v1; also F1 at 0.5 and pixel AP (no threshold)
  - inference: one pass per image, NO flips (same as the validation that chose the thresholds), tiles 512, stride 384
  - Test rows: the frozen leakage-free Test split (stage15 test_rows + read gate), two file versions of the same images
    (original files, re-saved Q95 files), and CASIA v1 via the stage60 inventory
  - paired bootstrap Single-Q minus Control-O: 10,000 resamples, seed 2026, clustered by group for CASIA v2 and
    IMD2020, per image for CASIA v1 (same code as stage21)
Parts: ctrl_orig_casia, ctrl_orig_imd, ctrl_q95_casia, ctrl_q95_imd, ctrl_v1,
       q_orig_casia,    q_orig_imd,    q_q95_casia,    q_q95_imd,    q_v1

Put this file in   C:\\Users\\ASUS\\OneDrive\\Pictures\\IMD2020بري فاينل\\22_ORIG_CONTROL\\22b_TEST_CONTROL.py
Results: 22_ORIG_CONTROL\\reports\\test22b_FULL\\<part>\\ + control_bootstrap.csv + summary.json + run log.
"""
from collections import Counter
from datetime import datetime
from pathlib import Path
import csv
import gc
import importlib.util
import sys
import time
import traceback
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BASE = HERE.parent

# ======================= SETTINGS
MODE = 'FULL'         # 'SMOKE' -> 'FULL'
# =======================

MODELS = {'ctrl': (BASE / '22_ORIG_CONTROL', 'orig_r34_seed2026_FULL100'),
          'q': (BASE / '10_Q95_TRAIN', 'q95_r34_seed2026_FULL100')}
PARTS = tuple(f'{m}_{p}' for m in ('ctrl', 'q') for p in ('orig_casia', 'orig_imd', 'q95_casia', 'q95_imd', 'v1'))
B, SEED = 10000, 2026


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    return m


S15 = module_at('stage15_for22b', BASE / '15_Q95_TEST' / '15_TEST_Q95.py')     # its main() is not run
S67, E, T03 = S15.S67, S15.E, S15.T03
require, read_json = E.require, S15.read_json
OUT = HERE / 'reports' / 'test22b_FULL'


def policy(kind):
    root, run = MODELS[kind]
    p = read_json(root / 'reports' / run / 'freeze_policy.json')
    s = read_json(root / 'reports' / run / 'summary.json')
    require(p.get('valid') and not p.get('smoke_only') and not p.get('uses_TTA'), f'{kind}: freeze policy not valid')
    require(s.get('status') == 'JOINT_FULL_PASSED' and not s.get('test_evaluated'), f'{kind}: run did not pass')
    ckpt = root / 'checkpoints' / run / 'best_checkpoint.pt'
    return ckpt, p


def load_model(kind, torch, torchvision, nn, srm, log, device):
    ckpt, p = policy(kind)
    require(E.sha256(ckpt) == p['checkpoint_sha256'], f'{kind}: checkpoint differs from its freeze policy')
    T03.MODEL = 'r34'
    make, _, count = T03.initial_state(torch, torchvision, nn, srm, log)
    saved = torch.load(ckpt, map_location='cpu', weights_only=True)
    require(saved.get('purpose') == 'JOINT_CASIA_IMD_NATIVE_BEST_EMA' and saved.get('epoch') == p['epoch'],
            f'{kind}: wrong checkpoint')
    model = make(); model.load_state_dict(saved['model_state_dict'], strict=True); del saved
    require(sum(q.numel() for q in model.parameters()) == count, 'Parameter count changed')
    log(f"Loaded {kind}: {MODELS[kind][1]} | epoch {p['epoch']} | SHA256 matches | thresholds {p['thresholds_single_model']}")
    return model.to(device).eval(), p['thresholds_single_model']


def thresholds(t):
    return {'threshold_primary': t, 'threshold_low_miss': t, 'block32_threshold': 0.5, 'detection_threshold': 0.5}


def part_done(part):
    f = OUT / part / 'summary.json'
    return f.is_file() and read_json(f).get('status') == 'PART_PASSED'


def run(log):
    T03.verify_recipe()
    for kind in MODELS:
        policy(kind)
    todo = [p for p in PARTS if MODE == 'SMOKE' or not part_done(p)]
    for p in PARTS:
        if p not in todo:
            log(f'Part {p}: already passed - skipped (one run only)')
    root = OUT if MODE == 'FULL' else HERE / 'reports' / datetime.now().strftime('test22b_SMOKE_%Y%m%d_%H%M%S')
    if todo:
        import cv2, torch, torchvision
        from torch import nn
        srm, recipe, tools = T03.load_casia_modules()
        device = E.setup_cuda(torch, 2026)
        loaded = {}
        for part in todo:
            kind, rest = part.split('_', 1)
            if kind not in loaded:
                loaded.clear(); gc.collect(); torch.cuda.empty_cache()
                loaded[kind] = load_model(kind, torch, torchvision, nn, srm, log, device)
            model, thr = loaded[kind]
            folder = root / part; folder.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter(); log('=' * 60, f'\nPART {part} | {MODE}')
            col = S67.Collector(tools)
            if rest == 'v1':
                s60 = module_at('stage60_for22b', S15.STAGE60)
                e52 = module_at('ens52_for22b', s60.CODE_DIR / '52_ensemble_tta.py')
                rows, excluded = s60.build_inventory(e52.native)
                if MODE == 'SMOKE':
                    rows = s60.select_smoke(rows)
                notes = []
                log(f'CASIA v1 images: {len(rows)} {dict(Counter(r["tamper_type"] for r in rows))}')
                for i, row in enumerate(rows):
                    rgb, gt = s60.read_pair(row, cv2, e52.native, notes)
                    lg, dt = S67.infer(model, rgb, device, torch)
                    col.add(row['filename'], row['filename'], row['tamper_type'] if row['class'] == 'Tp' else '',
                            int(row['class'] == 'Tp'), lg, dt, gt > 0)
                    if i == 0 or (i + 1) % 200 == 0 or i + 1 == len(rows):
                        log(f'  {part} {i + 1}/{len(rows)} | {(time.perf_counter() - t0) / 60:.1f} min')
                a, b = col.arrays(); np.savez_compressed(folder / 'histograms.npz', **a)
                results = S67.evaluate(a, b, thresholds(thr['CASIA']), clustered=False)
                extra = {'excluded': len(excluded), 'mask_notes': len(notes)}
            else:
                version, ds = rest.split('_')
                dataset = 'CASIA' if ds == 'casia' else 'IMD2020'
                rows = S15.test_rows(dataset, 'q95' if version == 'q95' else 'original')
                if MODE == 'SMOKE':
                    rows = E.smoke_subset(rows, 3, 3)
                guard = S15.TestGuard(S15.Q.DATA_ROOT, rows)
                fmt = Counter(Path(r['image']).suffix.lower() for r in rows)
                log(f'{dataset} Test ({version} files): {len(rows)} images | formats {dict(fmt)}')
                for i, row in enumerate(rows):
                    rgb, mask = E.load_pair(row, guard)
                    lg, dt = S67.infer(model, rgb, device, torch)
                    col.add(row['name'], row['group'], row['kind'], row['label'], lg, dt, mask > 0)
                    if i == 0 or (i + 1) % 200 == 0 or i + 1 == len(rows):
                        log(f'  {part} {i + 1}/{len(rows)} | {(time.perf_counter() - t0) / 60:.1f} min')
                    if (i + 1) % 100 == 0:
                        gc.collect(); torch.cuda.empty_cache()
                require(not guard.blocked, 'Unexpected read attempt')
                a, b = col.arrays(); np.savez_compressed(folder / 'histograms.npz', **a)
                results = S67.evaluate(a, b, thresholds(thr[dataset]), clustered=(dataset == 'IMD2020'))
                extra = {'read_guard': {'test_file_reads': guard.reads, 'blocked_attempts': len(guard.blocked)},
                         'formats': dict(fmt)}
            summary = {'status': 'PART_PASSED' if MODE == 'FULL' else 'PART_SMOKE_PASSED', 'part': part, 'mode': MODE,
                       'model': MODELS[kind][1], 'tta': 'none', 'results': results,
                       'minutes': (time.perf_counter() - t0) / 60, 'program_sha256': E.sha256(Path(__file__)),
                       'thresholds_chosen_here': False, 'weights_updated': False, **extra}
            E.atomic_json(folder / 'summary.json', summary)
            r = results
            log(f"{part}: F1 {r['macro_f1_primary']:.4f} (thr {r['thresholds']['threshold_primary']:.3f}) | "
                f"F1@.5 {r['macro_f1_0.5']:.4f} | pooled@.5 {r['pooled_f1_0.5']:.4f} | AP {r['macro_AP']:.4f} | "
                f"AUC {r['detection_AUC']:.4f} | zero {r['zero_overlap']}/{r['tampered_images']}")
            for k, v in r.get('per_type', {}).items():
                log(f"   {k}: F1 {v['macro_f1_primary']:.4f} | pooled@.5 {v['pooled_f1_0.5']:.4f} | n {v['images']}")
            log(f'PART {part} {summary["status"]} | {summary["minutes"]:.0f} min')
            del col, a, b; gc.collect()
    if MODE == 'SMOKE':
        log("STATUS = TEST22b_SMOKE_PASSED | now set MODE = 'FULL' (about 1 h)"); return
    finish(log)


# ------------------------------------------------------------------ paired bootstrap (same code as stage21)
def f1(a, t):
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
    return np.percentile(m, [2.5, 97.5])


def finish(log):
    if not all(part_done(p) for p in PARTS):
        log('Some parts are not finished yet - press F5 again to continue.'); return
    R = {p: read_json(OUT / p / 'summary.json')['results'] for p in PARTS}
    rows = []
    for test, clustered in (('orig_casia', True), ('orig_imd', True), ('q95_casia', True), ('q95_imd', True), ('v1', False)):
        o = dict(np.load(OUT / f'ctrl_{test}' / 'histograms.npz')); q = dict(np.load(OUT / f'q_{test}' / 'histograms.npz'))
        pos = {n: i for i, n in enumerate(o['name'])}; idx = np.array([pos[n] for n in q['name']])
        require((o['labels'][idx] == q['labels']).all(), test + ': labels differ')
        L = q['labels'] == 1; grp = q['group'][L] if clustered else q['name'][L]
        to = R[f'ctrl_{test}']['thresholds']['threshold_primary']; tq = R[f'q_{test}']['thresholds']['threshold_primary']
        for metric, vq, vo in (('F1 frozen thr', f1(q, tq), f1(o, to)[idx]), ('F1 at 0.5', f1(q, 0.5), f1(o, 0.5)[idx]),
                               ('AP', q['exact_pixel_AP'], o['exact_pixel_AP'][idx])):
            d = (vq - vo)[L]; ci = boot(d, grp)
            rows.append({'test': test, 'metric': metric, 'tampered': int(L.sum()), 'groups': len(np.unique(grp)),
                         'control_O': round(float(vo[L].mean()), 4), 'single_Q': round(float(vq[L].mean()), 4),
                         'diff': round(float(d.mean()), 4), 'ci_low': round(float(ci[0]), 4), 'ci_high': round(float(ci[1]), 4),
                         'significant': 'yes' if ci[0] > 0 or ci[1] < 0 else 'no'})
    with (OUT / 'control_bootstrap.csv').open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    E.atomic_json(OUT / 'summary.json', {'status': 'TEST22b_FULL_PASSED', 'bootstrap': rows,
                                         'parts': {p: {k: R[p][k] for k in ('macro_f1_primary', 'macro_f1_0.5', 'pooled_f1_0.5',
                                                                           'macro_AP', 'detection_AUC', 'zero_overlap')}
                                                   for p in PARTS}})
    log('\nCONTROL TABLE - macro pixel F1 at each model\'s own frozen threshold (Test, single model, no TTA)')
    log('  test set            Control-O   Single-Q')
    for test, name in (('orig_casia', 'CASIA v2 original'), ('q95_casia', 'CASIA v2 Q95'), ('orig_imd', 'IMD2020 original'),
                       ('q95_imd', 'IMD2020 Q95'), ('v1', 'CASIA v1')):
        log(f"  {name:18s}  {R[f'ctrl_{test}']['macro_f1_primary']:.4f}      {R[f'q_{test}']['macro_f1_primary']:.4f}")
    log('\nPaired bootstrap, Single-Q minus Control-O (95% CI):')
    for r in rows:
        log(f"  {r['test']:10s} {r['metric']:13s} O {r['control_O']:.4f} Q {r['single_Q']:.4f} diff {r['diff']:+.4f} "
            f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] {r['significant']}")
    log('STATUS = TEST22b_FULL_PASSED | send reports\\test22b_FULL_run_log.txt')


def main():
    require(MODE in ('SMOKE', 'FULL'), "MODE must be 'SMOKE' or 'FULL'")
    (HERE / 'reports').mkdir(exist_ok=True)
    log = E.Logger(HERE / 'reports' / f'test22b_{MODE}_run_log.txt')
    log('STAGE22b CONTROL TEST |', MODE, '|', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    try:
        run(log)
    except BaseException as error:
        log('STATUS = TEST22b_FAILED |', error); log(traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
