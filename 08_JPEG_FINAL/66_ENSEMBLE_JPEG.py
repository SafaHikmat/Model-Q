"""Stage66 (stage A) - JPEG-augmented joint models: choose the ensemble and freeze ALL thresholds on VALIDATION ONLY.
Run in Python IDLE with F5.   MODE = 'SMOKE' (about 5 min)  ->  MODE = 'VALIDATION' (about 2-3 h).

Why: if the supervisor approves the JPEG-augmented joint model (CASIA v2 + IMD2020 + JPEG augmentation) as the main
model, its final ensemble and thresholds must be fixed BEFORE any Test image is seen. This program does only that.
Test is never read here. The Test evaluation (stage B) is a separate program, run once, only after the decision.

Models (05_JOINT_JPEG, all FULL runs passed, same recipe, same data, same JPEG plan; only encoder and seed differ):
  jointjpeg_r18_seed2026/2027/2028_FULL  (ResNet18 + SRM)      jointjpeg_r34_seed2026/2027/2028_FULL  (ResNet34 + SRM)
Configs (same as CASIA stage56 and IMD2020 04_ENSEMBLE):
  A_R18x3_flip4   3 x ResNet18 x 4 flips (id, h, v, hv)     12 passes
  B_R34x3_flip4   3 x ResNet34 x 4 flips                    12 passes
  C_all6_flip4    all six models x 4 flips                  24 passes
  Combination: mean of the stitched pixel logits (flipped back) and mean of the image detection logits
               (detection logit of one pass = max tile logit), sigmoid after averaging.
Rules (predeclared 2026-11-18, before any number of this stage was seen):
  CHOICE    : highest mean of (CASIA v2 Validation macro F1, IMD2020 Validation macro F1), each at its own threshold
              under the Au pixel FP cap 1%; a config is eligible only if BOTH caps are met (same rule as the training).
  Frozen per dataset (CASIA, IMD2020) for the chosen config:
    primary   = threshold of the best constrained Validation macro F1
    low_miss  = lowest threshold whose macro F1 is within 0.002 of the best and Au pixel FP <= 1%
    block32   = threshold of the best Validation macro block F1 (32x32, block score = max probability) under Au block FP <= 1%
    detection = image-level threshold with the highest Validation balanced accuracy (grid 0.001..0.999; ties -> the
                one closest to 0.5). The fixed 0.5 is also reported, as before.
  Reproduction check: every single model (identity pass only) must reproduce its training Validation F1 on BOTH
  datasets (difference <= 0.0005).
No training, no weight changes, no compression of Validation images, Test never read.

Put this file in   C:\\Users\\ASUS\\OneDrive\\Pictures\\IMD2020بري فاينل\\08_JPEG_FINAL\\66_ENSEMBLE_JPEG.py
"""
from datetime import datetime
from pathlib import Path
import gc
import json
import sys
import time
import traceback
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
TRAIN03 = HERE.parent / '03_TRAIN'
JOINT04 = HERE.parent / '04_JOINT'
JPEG05 = HERE.parent / '05_JOINT_JPEG'
sys.path.insert(0, str(TRAIN03)); sys.path.insert(0, str(JOINT04))

# ======================= SETTINGS
MODE = 'VALIDATION'        # 'SMOKE' -> 'VALIDATION'
BATCH = 4               # tiles per forward pass
CASIA_ORIGINAL = Path(r'D:\dataset\CASIA_Split_Original_v2')          # read only
GEOMETRY_CSV = Path(r'C:\Users\ASUS\OneDrive\Documents\فاينل\original\04_Approved_Networks_Original_20261025_171356_341199'
                    r'\Dataset_Metadata\preprocessing_geometry_and_fidelity.csv')
# =======================

NATIVE45_SHA256 = 'dcbc632dd41669e7dc056d4f76af445a0c2c7aea52d55fe06e8d971a45e0f2a0'
SEEDS = (2026, 2027, 2028)
FLIPS = ('id', 'h', 'v', 'hv')
R18 = [('r18', s) for s in SEEDS]
R34 = [('r34', s) for s in SEEDS]
CONFIGS = {'A_R18x3_flip4': [(m, f) for m in R18 for f in FLIPS],
           'B_R34x3_flip4': [(m, f) for m in R34 for f in FLIPS],
           'C_all6_flip4': [(m, f) for m in R18 + R34 for f in FLIPS]}
SINGLES = {f'single_{e}_{s}': (e, s) for e, s in R18 + R34}
DATASETS = ('CASIA', 'IMD2020')
CAP = 0.01
LOW_MISS_TOLERANCE = 0.002
BLOCK = 32
BOOTSTRAP = 5000

import imd_engine as E
import TRAIN_IMD as T03
import joint_engine as J

require = E.require


# ------------------------------------------------------------------ models
def finished_runs():
    runs = {}
    for e, s in R18 + R34:
        name = f'jointjpeg_{e}_seed{s}_FULL'
        summ = JPEG05 / 'reports' / name / 'summary.json'
        require(summ.is_file(), 'Missing finished run: ' + name)
        info = json.loads(summ.read_text(encoding='utf-8'))
        require(info.get('status') == 'JOINT_FULL_PASSED' and info['freeze_policy']['valid'], 'Run not valid: ' + name)
        require('jpeg_augmentation' in info, 'Run has no JPEG augmentation record: ' + name)
        ckpt = JPEG05 / 'checkpoints' / name / 'best_checkpoint.pt'
        require(ckpt.is_file(), 'Missing checkpoint: ' + str(ckpt))
        require(E.sha256(ckpt) == info['freeze_policy']['checkpoint_sha256'], 'Checkpoint changed after training: ' + name)
        runs[(e, s)] = {'name': name, 'checkpoint': ckpt, 'sha256': info['freeze_policy']['checkpoint_sha256'],
                        'epoch': info['best_epoch'],
                        'val_f1': {d: info['validation'][d]['macro_f1_constrained'] for d in DATASETS}}
    return runs


def load_models(runs, torch, torchvision, nn, srm, log, device):
    makers = {}
    for e in ('r18', 'r34'):
        T03.MODEL = e
        make, _, count = T03.initial_state(torch, torchvision, nn, srm, log)
        makers[e] = (make, count)
    models = {}
    for (e, s), r in runs.items():
        saved = torch.load(r['checkpoint'], map_location='cpu', weights_only=True)
        require(saved.get('purpose') == 'JOINT_CASIA_IMD_NATIVE_BEST_EMA' and saved.get('epoch') == r['epoch'],
                'Wrong checkpoint content: ' + r['name'])
        model = makers[e][0]()
        model.load_state_dict(saved['model_state_dict'], strict=True); del saved
        require(sum(p.numel() for p in model.parameters()) == makers[e][1], 'Parameter count changed')
        models[(e, s)] = model.to(device).eval()
        log(f"Loaded {r['name']} | best epoch {r['epoch']} | training Validation F1 CASIA {r['val_f1']['CASIA']:.4f}, "
            f"IMD2020 {r['val_f1']['IMD2020']:.4f}")
    return models


# ------------------------------------------------------------------ inference (as 04_ENSEMBLE)
def flip(array, kind):
    if kind == 'id': return array
    if kind == 'h': return np.ascontiguousarray(array[:, ::-1])
    if kind == 'v': return np.ascontiguousarray(array[::-1, :])
    if kind == 'hv': return np.ascontiguousarray(array[::-1, ::-1])
    raise ValueError(kind)


def infer(model, rgb, device, torch):
    h, w = rgb.shape[:2]; grid = E.boxes(w, h); empty = np.zeros((h, w), np.uint8)
    tile_logits, det = [], []
    for start in range(0, len(grid), BATCH):
        tuples = [E.make_patch(rgb, empty, b) for b in grid[start:start + BATCH]]
        x = torch.from_numpy(np.stack([p.transpose(2, 0, 1) for p, _, _ in tuples]).astype(np.float32) / 255).to(device)
        v = torch.from_numpy(np.stack([q[None] for _, _, q in tuples]).astype(np.float32)).to(device)
        with torch.no_grad():
            out = model(x, v)
        values = out['mask_logits'][:, 0].float().cpu().numpy(); scores = out['detection_logits'].float().cpu().numpy()
        require(np.isfinite(values).all() and np.isfinite(scores).all(), 'Nonfinite inference')
        tile_logits.extend(values); det.extend(scores.tolist())
    return E.stitch(w, h, grid, tile_logits), float(max(det)), len(grid)


def block_stats(prob, truth, b=BLOCK):
    h, w = prob.shape; nh, nw = -(-h // b), -(-w // b)
    G = np.zeros((nh * b, nw * b), np.float32); G[:h, :w] = truth
    V = np.zeros((nh * b, nw * b), np.float32); V[:h, :w] = 1
    M = np.full((nh * b, nw * b), -1, np.float32); M[:h, :w] = prob
    r = lambda a: a.reshape(nh, b, nw, b)
    count = r(V).sum((1, 3))
    return r(M).max((1, 3)).ravel(), (r(G).sum((1, 3)) / count).ravel()


class State:
    def __init__(self):
        self.d = {k: [] for k in ('image', 'group', 'labels', 'pos_hist', 'neg_hist', 'detection_probability',
                                  'exact_pixel_AP', 'GT_pixels')}

    def add(self, row, logits, det_logit, truth, tools):
        prob = E.stable_sigmoid(logits)
        p, q = tools.histograms_for_image(prob, np.ones_like(truth), truth)
        self.d['image'].append(row['image']); self.d['group'].append(row['group']); self.d['labels'].append(row['label'])
        self.d['pos_hist'].append(p); self.d['neg_hist'].append(q)
        self.d['detection_probability'].append(float(E.stable_sigmoid(np.array([det_logit]))[0]))
        self.d['exact_pixel_AP'].append(tools.exact_average_precision(logits.ravel(), truth.ravel()) if row['label'] else -1.)
        self.d['GT_pixels'].append(int(truth.sum()))
        return prob

    def arrays(self):
        return {'image': np.asarray(self.d['image']), 'group': np.asarray(self.d['group']),
                'labels': np.asarray(self.d['labels'], np.int8),
                'pos_hist': np.stack(self.d['pos_hist']).astype(np.int64), 'neg_hist': np.stack(self.d['neg_hist']).astype(np.int64),
                'detection_probability': np.asarray(self.d['detection_probability'], np.float32),
                'exact_pixel_AP': np.asarray(self.d['exact_pixel_AP'], np.float64),
                'GT_pixels': np.asarray(self.d['GT_pixels'], np.int64)}


# ------------------------------------------------------------------ metrics (as 04_ENSEMBLE)
def at_threshold(a, t):
    k = int(round(t * 1000)); pos, neg = a['pos_hist'], a['neg_hist']; L = a['labels'] == 1; A = ~L
    tp = pos[:, k:].sum(1); fp = neg[:, k:].sum(1); gt = pos.sum(1)
    f1 = 2 * tp / np.maximum(gt + tp + fp, 1)
    return {'threshold': float(t), 'macro_f1': float(f1[L].mean()), 'zero_overlap': int((L & (tp == 0)).sum()),
            'au_pixel_fp_rate': float(fp[A].sum() / (pos[A].sum() + neg[A].sum())),
            'au_images_with_alarm': int((A & (fp > 0)).sum()), 'per_image_f1': f1}


def detection(a, t=0.5):
    s, y = a['detection_probability'], a['labels'] == 1; p = s >= t
    tpr = (p & y).sum() / y.sum(); tnr = (~p & ~y).sum() / (~y).sum()
    return {'threshold': float(t), 'accuracy': float((p == y).mean()), 'balanced_accuracy': float((tpr + tnr) / 2),
            'Au_flagged': int((p & ~y).sum()), 'Au_total': int((~y).sum()), 'Tp_missed': int((~p & y).sum()),
            'Tp_total': int(y.sum())}


def best_detection(a):
    """Predeclared: highest Validation balanced accuracy; ties -> threshold closest to 0.5."""
    cands = [detection(a, k / 1000) for k in range(1, 1000)]
    top = max(c['balanced_accuracy'] for c in cands)
    best = [c for c in cands if c['balanced_accuracy'] >= top - 1e-12]
    return min(best, key=lambda c: abs(c['threshold'] - 0.5))


def summarise(a, tools):
    L = a['labels'] == 1
    r = tools.validation_summary(a['pos_hist'], a['neg_hist'], a['labels'], a['detection_probability'],
                                 au_fp_cap=CAP, exact_macro_ap=float(a['exact_pixel_AP'][L].mean()))
    m = at_threshold(a, r['threshold_constrained'])
    r['zero_overlap'] = m['zero_overlap']; r['au_images_with_alarm'] = m['au_images_with_alarm']
    r['detection_at_0.5'] = detection(a)
    return r


def pick_low_miss(a, best_f1, best_t):
    for k in range(1, int(round(best_t * 1000)) + 1):
        m = at_threshold(a, k / 1000)
        if m['au_pixel_fp_rate'] <= CAP and m['macro_f1'] >= best_f1 - LOW_MISS_TOLERANCE:
            return k / 1000, m
    return best_t, at_threshold(a, best_t)


def block_eval(blocks, labels, t):
    s, g, im = blocks['max'], blocks['gt'], blocks['image']
    n = len(labels); L = labels == 1; A = ~L; G = g > 0; P = s >= t; nb = np.bincount(im, minlength=n)
    tp = np.bincount(im, weights=P & G, minlength=n); fp = np.bincount(im, weights=P & ~G, minlength=n)
    fn = np.bincount(im, weights=~P & G, minlength=n); valid = L & (tp + fn > 0)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return {'threshold': float(t), 'macro_block_F1': float(f1[valid].mean()), 'zero_overlap': int((valid & (tp == 0)).sum()),
            'Au_block_FP': float(fp[A].sum() / nb[A].sum()), 'Au_images_with_alarm': int((A & (fp > 0)).sum())}


def cluster_bootstrap(base, other, groups, n=BOOTSTRAP, seed=2026):
    d = other - base; ug = np.unique(groups); idx = {g: np.flatnonzero(groups == g) for g in ug}
    rng = np.random.default_rng(seed); means = []
    for _ in range(n):
        ii = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))]); means.append(d[ii].mean())
    return {'mean_difference': float(d.mean()), 'CI95_low': float(np.percentile(means, 2.5)),
            'CI95_high': float(np.percentile(means, 97.5)),
            'images_improved': int((d > 1e-9).sum()), 'images_worse': int((d < -1e-9).sum()),
            'resampling': 'tampered images, clustered by group (IMD2020: original-photo folder; CASIA: image)'}


# ------------------------------------------------------------------ main run
def run(folder, log):
    T03.verify_recipe()
    native_file = JOINT04 / 'casia_native' / 'native_inputs45.py'
    require(E.sha256(native_file) == NATIVE45_SHA256, 'native_inputs45.py differs from the CASIA pinned copy')
    log('Recipe files and CASIA native_inputs45.py verified (SHA256)')
    runs = finished_runs()
    log('Six finished JPEG runs found; checkpoint SHA256 match their freeze policies')

    imd_root, imd_rows, split_summary = E.load_split(T03.SPLIT_DIR)
    native = T03.module_at('native_inputs45', native_file)
    casia_rows, _ = J.load_casia(native, CASIA_ORIGINAL, GEOMETRY_CSV)
    imd_rows = J.tag_imd(imd_rows)
    val = {'CASIA': casia_rows['val'], 'IMD2020': imd_rows['val']}
    if MODE == 'SMOKE':
        val = {d: J.smoke_subset(v, 3, 3) for d, v in val.items()}
    import cv2
    reader = J.JointReader(native, CASIA_ORIGINAL, imd_root, {'val': val['CASIA']}, {'val': val['IMD2020']}, cv2)
    log(f"{MODE} | Validation CASIA {len(val['CASIA'])} + IMD2020 {len(val['IMD2020'])} images | 24 passes per image | "
        f"Train and Test not in the read allowlist")

    import torch, torchvision
    from torch import nn
    srm, recipe, tools = T03.load_casia_modules()
    device = E.setup_cuda(torch, 2026)
    models = load_models(runs, torch, torchvision, nn, srm, log, device)

    arrays, blk = {}, {}
    started = time.perf_counter(); done = 0; total = sum(len(v) for v in val.values())
    for d in DATASETS:
        states = {n: State() for n in list(CONFIGS) + list(SINGLES)}
        blocks = {n: {'max': [], 'gt': [], 'image': []} for n in CONFIGS}
        for i, row in enumerate(val[d]):
            rgb, mask = reader.load(row); truth = mask > 0
            sums = {'r18': [None, 0.0], 'r34': [None, 0.0]}
            for (e, s) in R18 + R34:
                for kind in FLIPS:
                    logits, det, _ = infer(models[(e, s)], flip(rgb, kind), device, torch)
                    logits = flip(logits, kind)
                    if kind == 'id':
                        states[f'single_{e}_{s}'].add(row, logits, det, truth, tools)
                    sums[e][0] = logits.astype(np.float64) if sums[e][0] is None else sums[e][0] + logits
                    sums[e][1] += det
                    del logits
            combos = {'A_R18x3_flip4': (sums['r18'][0] / 12, sums['r18'][1] / 12),
                      'B_R34x3_flip4': (sums['r34'][0] / 12, sums['r34'][1] / 12),
                      'C_all6_flip4': ((sums['r18'][0] + sums['r34'][0]) / 24, (sums['r18'][1] + sums['r34'][1]) / 24)}
            for name, (lg, dt) in combos.items():
                prob = states[name].add(row, lg.astype(np.float32), dt, truth, tools)
                mx, g = block_stats(prob, truth.astype(np.float32))
                blocks[name]['max'].append(mx.astype(np.float32)); blocks[name]['gt'].append(g.astype(np.float32))
                blocks[name]['image'].append(np.full(len(mx), i, np.int32))
            del sums, combos, rgb, mask
            done += 1
            if done == 1 or done % 25 == 0 or i + 1 == len(val[d]):
                el = (time.perf_counter() - started) / 60
                log(f'  {d} {i + 1}/{len(val[d])} | {el:.1f} min | about {el / done * (total - done):.0f} min left')
            if done % 50 == 0:
                gc.collect(); torch.cuda.empty_cache()
        arrays[d] = {n: s.arrays() for n, s in states.items()}
        blk[d] = {n: {k: np.concatenate(v[k]) for k in v} for n, v in blocks.items()}
        for n in CONFIGS:
            E.atomic_npz(folder / f'{d}_{n}_validation_histograms.npz', arrays[d][n])
            E.atomic_npz(folder / f'{d}_{n}_validation_blocks32.npz', blk[d][n])
    rs = reader.summary()
    require(rs['blocked_attempts'] == 0 and rs['CASIA_train_reads'] == 0 and rs['IMD_train_reads'] == 0,
            'A read outside Validation was attempted')

    if MODE == 'SMOKE':
        out = {d: {n: at_threshold(a, 0.5)['macro_f1'] for n, a in arrays[d].items()} for d in DATASETS}
        E.atomic_json(folder / 'summary.json', {'status': 'ENS66_SMOKE_PASSED', 'images': {d: len(v) for d, v in val.items()},
                      'smoke_F1_at_0.5': out, 'read_guard': rs,
                      'peak_cuda_allocated_mib': torch.cuda.max_memory_allocated(device) / 2 ** 20})
        log(f'Peak GPU memory {torch.cuda.max_memory_allocated(device) / 2 ** 20:.0f} MiB')
        log("STATUS = ENS66_SMOKE_PASSED | now set MODE = 'VALIDATION'")
        return

    results = {d: {n: summarise(a, tools) for n, a in arrays[d].items()} for d in DATASETS}
    checks = {}
    for n, (e, s) in SINGLES.items():
        for d in DATASETS:
            got, ref = results[d][n]['macro_f1_constrained'], runs[(e, s)]['val_f1'][d]
            checks[f'{n}_{d}'] = {'this_program': got, 'training_run': ref, 'abs_diff': abs(got - ref)}
    bad = {k: c for k, c in checks.items() if c['abs_diff'] > 5e-4}
    require(not bad, 'Reproduction check failed: ' + json.dumps(bad))
    log('Reproduction check passed: every single model reproduces its training Validation F1 on both datasets')

    table = []
    for n in CONFIGS:
        rec = {'config': n, 'passes': len(CONFIGS[n])}
        for d in DATASETS:
            r = results[d][n]; det = r['detection_at_0.5']
            rec.update({f'{d}_constraint_met': r['constraint_met'], f'{d}_threshold': r['threshold_constrained'],
                        f'{d}_macro_f1': r['macro_f1_constrained'], f'{d}_macro_f1_at_0.5': r['macro_f1_fixed'],
                        f'{d}_macro_ap': r['macro_ap'], f'{d}_detection_auc': r['detection_auc'],
                        f'{d}_Au_pixel_FP': r['au_pixel_fp_rate_constrained'], f'{d}_zero_overlap': r['zero_overlap'],
                        f'{d}_Au_flagged_0.5': det['Au_flagged'], f'{d}_det_balanced_accuracy_0.5': det['balanced_accuracy']})
        rec['eligible'] = all(rec[f'{d}_constraint_met'] for d in DATASETS)
        rec['score_mean_f1'] = float(np.mean([rec[f'{d}_macro_f1'] for d in DATASETS]))
        table.append(rec)
    eligible = [t for t in table if t['eligible']]
    require(bool(eligible), 'No config met both Au pixel FP caps')
    best = max(eligible, key=lambda t: t['score_mean_f1'])
    chosen = best['config']

    frozen, paired = {}, {}
    for d in DATASETS:
        a = arrays[d][chosen]; labels = a['labels']
        t_primary = best[f'{d}_threshold']
        low_t, low_m = pick_low_miss(a, best[f'{d}_macro_f1'], t_primary)
        sweep = [block_eval(blk[d][chosen], labels, k / 1000) for k in range(5, 1000, 5)]
        ok = [b for b in sweep if b['Au_block_FP'] <= CAP]
        require(bool(ok), f'{d}: no block threshold met the Au block FP cap')
        bbest = max(ok, key=lambda b: b['macro_block_F1'])
        det_best = best_detection(a)
        frozen[d] = {'threshold_primary': t_primary, 'threshold_low_miss': low_t, 'block32_threshold': bbest['threshold'],
                     'detection_threshold': det_best['threshold'],
                     'Validation': {'primary_macro_f1': best[f'{d}_macro_f1'],
                                    'low_miss': {k: v for k, v in low_m.items() if k != 'per_image_f1'},
                                    'block32': bbest, 'detection_chosen': det_best, 'detection_at_0.5': detection(a)}}
        groups = arrays[d]['A_R18x3_flip4']['group'][labels == 1]
        f1_of = lambda n: at_threshold(arrays[d][n], results[d][n]['threshold_constrained'])['per_image_f1'][labels == 1]
        paired[d] = {'B_minus_A': cluster_bootstrap(f1_of('A_R18x3_flip4'), f1_of('B_R34x3_flip4'), groups),
                     'C_minus_A': cluster_bootstrap(f1_of('A_R18x3_flip4'), f1_of('C_all6_flip4'), groups)}

    choice = {'config': chosen, 'members': CONFIGS[chosen], 'frozen_per_dataset': frozen,
              'selection': {'rule': 'highest mean of CASIA and IMD2020 constrained Validation macro F1; both caps met',
                            'score_mean_f1': best['score_mean_f1']},
              'checkpoints': {f'{e}_{s}': {'path': str(r['checkpoint']), 'sha256': r['sha256'], 'epoch': r['epoch']}
                              for (e, s), r in runs.items()},
              'split_sha256_IMD': {k: v['sha256'] for k, v in split_summary['splits'].items()},
              'program_sha256': E.sha256(Path(__file__)), 'engine_sha256': E.sha256(TRAIN03 / 'imd_engine.py'),
              'joint_engine_sha256': E.sha256(JOINT04 / 'joint_engine.py'),
              'frozen_on': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
              'selected_on': 'Validation only; rules predeclared in the file header',
              'Test': 'not read. Stage B (Test, once) runs only after the supervisor decides.'}
    E.atomic_json(folder / 'frozen_choice_JPEG.json', choice)
    E.atomic_json(folder / 'summary.json', {'status': 'ENS66_VALIDATION_PASSED', 'comparison': table,
                  'paired_cluster_bootstrap': paired, 'reproduction_check': checks,
                  'singles': {d: {n: {k: results[d][n][k] for k in ('macro_f1_constrained', 'macro_ap', 'detection_auc')}
                                  for n in SINGLES} for d in DATASETS},
                  'frozen_choice': choice, 'read_guard': rs, 'Test_pixels_read': 0})

    for d in DATASETS:
        log(f'\n{d} Validation')
        log('config            passes thr    F1      F1@.5   AP      AUC     AuFP    zero  AuFlag@.5')
        for t in table:
            log(f"{t['config']:17s} {t['passes']:3d}  {t[f'{d}_threshold']:.3f}  {t[f'{d}_macro_f1']:.4f}  "
                f"{t[f'{d}_macro_f1_at_0.5']:.4f}  {t[f'{d}_macro_ap']:.4f}  {t[f'{d}_detection_auc']:.4f}  "
                f"{t[f'{d}_Au_pixel_FP'] * 100:.2f}%  {t[f'{d}_zero_overlap']:4d}  {t[f'{d}_Au_flagged_0.5']:5d}")
        for k, p in paired[d].items():
            log(f"  {k}: {p['mean_difference']:+.4f} (95% CI {p['CI95_low']:+.4f} to {p['CI95_high']:+.4f})")
    log('\nmean score: ' + ' | '.join(f"{t['config']} {t['score_mean_f1']:.4f}" for t in table))
    log(f'\nCHOSEN = {chosen}')
    for d in DATASETS:
        f = frozen[d]; dc = f['Validation']['detection_chosen']; d5 = f['Validation']['detection_at_0.5']
        log(f"  {d:8s} pixel {f['threshold_primary']:.3f} | low-miss {f['threshold_low_miss']:.3f} | block32 "
            f"{f['block32_threshold']:.3f} | detection {dc['threshold']:.3f} (bal.acc {dc['balanced_accuracy']:.3f}, "
            f"Au flagged {dc['Au_flagged']}/{dc['Au_total']}; at 0.5: {d5['balanced_accuracy']:.3f}, "
            f"{d5['Au_flagged']}/{d5['Au_total']})")
    log('STATUS = ENS66_VALIDATION_PASSED | Test not read | send summary.json and run_log.txt')


def main():
    E.require(MODE in ('SMOKE', 'VALIDATION'), "MODE must be 'SMOKE' or 'VALIDATION'")
    if MODE == 'VALIDATION':
        for f in (HERE / 'reports').glob('ens66_VALIDATION_*/summary.json'):
            if json.loads(f.read_text(encoding='utf-8')).get('status') == 'ENS66_VALIDATION_PASSED':
                raise RuntimeError('Stage66 VALIDATION already done (one run only): ' + str(f.parent))
    folder = HERE / 'reports' / datetime.now().strftime(f'ens66_{MODE}_%Y%m%d_%H%M%S'); folder.mkdir(parents=True)
    log = E.Logger(folder / 'run_log.txt')
    log('STAGE66 JPEG ensemble |', MODE, '| no training | Test never read | reports =', folder)
    try:
        run(folder, log)
    except BaseException as error:
        E.atomic_json(folder / 'failure.json', {'status': 'ENS66_FAILED', 'error': str(error),
                                                'traceback': traceback.format_exc()})
        log('STATUS = ENS66_FAILED |', error)
        raise


if __name__ == '__main__':
    main()
