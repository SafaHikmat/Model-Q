"""IDLE/F5: Stage60 - cross-dataset TEST of the frozen final model on CASIA v1.0 (train v2 -> test v1).

Model  : C_all6_flip4 = ResNet18+SRM x3 + ResNet34+SRM x3, native-resolution tiling, 4-flip TTA
         (loaded with the SAME functions as stage52/56; no copy of model or tiling code here).
Frozen : thresholds read from frozen_choice56.json (chosen on CASIA v2 Validation only):
         primary 0.141 | low-miss 0.072 | block32 0.175. Also reported at the fixed 0.5.
         Nothing is tuned on CASIA v1. No training. No weights change.
Data   : Pham et al. 2019 release. Au = 800, Modified Tp/Tp/CM = 459, Modified Tp/Tp/Sp = 461 with mask
         (1 Sp image has no mask -> excluded and listed). Non-binary masks -> mask > 127, listed.
Limitation: CASIA v1 and v2 share source photographs -> this is not a fully independent test.

Order: MODE = 'SMOKE' (16 images, minutes) -> 'FULL' (1720 images).
Reports: a new folder under ./reports next to this file.
"""
from collections import Counter
from datetime import datetime
from pathlib import Path
import gc
import hashlib
import importlib.util
import json
import re
import sys
import time
import traceback
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent

# ======================= SETTINGS
MODE = 'FULL'   # 'SMOKE' -> 'FULL'
CASIA1_ROOT = Path(r'D:\dataset\CASIA v1')
FINAL_DIR = Path(r'C:\Users\ASUS\OneDrive\Documents\فاينل\AI_Final_Ensemble_6models')
BOOTSTRAP = 2000
# =======================

CODE_DIR = FINAL_DIR / '01_Code'
FROZEN_FILE = FINAL_DIR / '04_Frozen_Decisions' / 'frozen_choice56.json'
AU_DIR = CASIA1_ROOT / 'CASIA 1.0 dataset' / 'Au'
TP_DIRS = {'Copy-Move': CASIA1_ROOT / 'CASIA 1.0 dataset' / 'Modified Tp' / 'Tp' / 'CM',
           'Splicing': CASIA1_ROOT / 'CASIA 1.0 dataset' / 'Modified Tp' / 'Tp' / 'Sp'}
GT_DIRS = {'Copy-Move': CASIA1_ROOT / 'CASIA 1.0 groundtruth' / 'CM',
           'Splicing': CASIA1_ROOT / 'CASIA 1.0 groundtruth' / 'Sp'}
EXPECTED_COUNTS = {'Authentic': 800, 'Copy-Move': 459, 'Splicing': 461}
EXPECTED_FROZEN = {'config': 'C_all6_flip4', 'threshold_primary': 0.141,
                   'threshold_low_miss': 0.072, 'block32_threshold': 0.175}
V2_TEST_REFERENCE = {  # 03_Test/summary.json of the final model (CASIA v2 Test, 906 Tp + 1507 Au)
    'macro_f1_primary_0.141': 0.7980404346662213, 'macro_f1_fixed_0.5': 0.7808602194521743,
    'macro_f1_low_miss_0.072': 0.8010820015959503, 'macro_pixel_AP': 0.8967739660009905,
    'block32_F1_0.175': 0.844826846937501, 'detection_AUC': 0.9983835551825111,
    'detection_accuracy_0.5': 0.9726481558226274, 'Au_pixel_FP_rate_0.141': 0.0016735790520942928}
IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'}
BLOCK = 32


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module; spec.loader.exec_module(module)
    return module


def sha256_bytes(blob): return hashlib.sha256(blob).hexdigest()


def key_of(stem): return re.sub(r'(_gt|_mask)$', '', stem, flags=re.I).lower()


# ---------------------------------------------------------------- inventory
def build_inventory(native):
    for p in [AU_DIR, *TP_DIRS.values(), *GT_DIRS.values()]:
        native.require(p.is_dir(), 'Folder not found: ' + str(p))
    rows, excluded = [], []
    for p in sorted(AU_DIR.iterdir()):
        if p.suffix.lower() in IMAGE_EXT:
            rows.append({'filename': p.name, 'class': 'Au', 'tamper_type': 'Authentic', 'image_file': p, 'mask_file': None})
    for kind, folder in TP_DIRS.items():
        masks = {key_of(m.stem): m for m in GT_DIRS[kind].iterdir() if m.suffix.lower() in IMAGE_EXT}
        used = set()
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in IMAGE_EXT: continue
            m = masks.get(key_of(p.stem))
            if m is None:
                excluded.append({'file': str(p.relative_to(CASIA1_ROOT)), 'reason': 'no ground-truth mask'}); continue
            used.add(key_of(p.stem))
            rows.append({'filename': p.name, 'class': 'Tp', 'tamper_type': kind, 'image_file': p, 'mask_file': m})
        native.require(set(masks) == used, f'{kind}: masks without a matching image: ' + str(sorted(set(masks) - used))[:300])
    counts = dict(Counter(r['tamper_type'] for r in rows))
    native.require(counts == EXPECTED_COUNTS, 'Unexpected CASIA v1 counts: ' + json.dumps(counts))
    native.require(len({r['filename'] for r in rows}) == len(rows), 'Duplicate file names')
    return sorted(rows, key=lambda r: (r['class'], r['filename'])), excluded


def select_smoke(rows):
    out = []
    for kind, n in (('Authentic', 8), ('Copy-Move', 4), ('Splicing', 4)):
        out += [r for r in rows if r['tamper_type'] == kind][:n]
    return out


def read_pair(row, cv2, native, notes):
    blob = row['image_file'].read_bytes()
    bgr = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    native.require(bgr is not None and bgr.dtype == np.uint8 and bgr.ndim == 3, 'Cannot decode ' + row['filename'])
    h, w = bgr.shape[:2]
    row.update(original_width=w, original_height=h, image_sha256=sha256_bytes(blob))
    gt = np.zeros((h, w), np.uint8)
    if row['mask_file'] is not None:
        mblob = row['mask_file'].read_bytes(); row['mask_sha256'] = sha256_bytes(mblob)
        m = cv2.imdecode(np.frombuffer(mblob, np.uint8), cv2.IMREAD_UNCHANGED)
        native.require(m is not None, 'Cannot decode mask of ' + row['filename'])
        if m.ndim == 3: m = m[:, :, :3].max(axis=2)          # colour-saved mask -> any channel on
        values = np.unique(m)
        if not np.isin(values, (0, 255)).all():
            notes.append({'mask': str(row['mask_file'].relative_to(CASIA1_ROOT)), 'unique_values': int(len(values)),
                          'min': int(values.min()), 'max': int(values.max()), 'rule': 'mask > 127' if values.max() > 1 else 'mask > 0'})
        cut = 127 if values.max() > 1 else 0
        gt = np.where(m > cut, 255, 0).astype(np.uint8)
        native.require(gt.shape == (h, w), 'Mask size differs from image: ' + row['filename'])
        native.require(gt.any(), 'Empty mask after binarisation: ' + row['filename'])
    return np.ascontiguousarray(bgr[:, :, ::-1]), gt


# ---------------------------------------------------------------- metrics helpers
def subset(arrays, selected):
    n = len(arrays['labels'])
    return {k: v[selected] for k, v in arrays.items() if hasattr(v, '__len__') and len(v) == n}


def bootstrap_ci(values, n, seed=60):
    values = np.asarray(values, np.float64)
    if len(values) < 2: return None
    rng = np.random.default_rng(seed); means = values[rng.integers(0, len(values), (n, len(values)))].mean(1)
    return {'mean': float(values.mean()), 'CI95_low': float(np.percentile(means, 2.5)),
            'CI95_high': float(np.percentile(means, 97.5)), 'resampling': 'tampered images, iid'}


def oracle_diagnostic(arrays, common):
    """DIAGNOSTIC ONLY - threshold that would be best on v1 itself. Never reported as a result."""
    best = max((common.threshold_metrics(arrays, k / 1000) for k in range(1, 1000)), key=lambda m: m['macro_f1'])
    return {'threshold': best['threshold'], 'macro_f1': best['macro_f1'], 'au_pixel_fp_rate': best['au_pixel_fp_rate'],
            'NOTE': 'oracle threshold chosen ON CASIA v1 - only to show the calibration gap; NOT a valid test result'}


# ---------------------------------------------------------------- main run
def run(folder):
    import cv2
    import torch
    e52 = module_at('ens52_for60', CODE_DIR / '52_ensemble_tta.py')
    e53 = module_at('blocks53_for60', CODE_DIR / '53_block_maps.py')
    e56 = module_at('ens56_for60', CODE_DIR / '56_ensemble_r18_r34.py')
    native, evaluation, common, inputs = e52.native, e52.evaluation, e52.common, e52.inputs
    native.require(MODE in ('SMOKE', 'FULL'), "MODE must be 'SMOKE' or 'FULL'")

    frozen = common.read_json(FROZEN_FILE)
    for k, v in EXPECTED_FROZEN.items():
        native.require(frozen[k] == v, f'Frozen choice changed: {k} = {frozen[k]} (expected {v})')
    members = [(tuple(m), f) for m, f in frozen['members']]
    native.require(len(members) == 24, 'Expected 6 models x 4 flips = 24 passes')
    T_PRI, T_LOW, T_BLK = frozen['threshold_primary'], frozen['threshold_low_miss'], frozen['block32_threshold']
    if MODE == 'FULL':
        for f in (HERE / 'reports').glob('v1_FULL_*/summary.json'):
            if common.read_json(f).get('status') == 'V1_FULL_PASSED':
                raise RuntimeError('CASIA v1 FULL test already done (one run only): ' + str(f.parent))

    rows, excluded = build_inventory(native)
    if MODE == 'SMOKE': rows = select_smoke(rows)
    print(MODE, '| CASIA v1 images =', len(rows), dict(Counter(r['tamper_type'] for r in rows)),
          '| excluded =', len(excluded), flush=True)

    # models: exactly the stage52 (ResNet18) and stage56 (ResNet34) loaders, checksums verified inside
    policy = common.read_json(e52.CODE51 / 'reference' / 'approved_frozen_policy50.json')
    records = {r['entry_id']: r for r in policy['all12_policies']}
    entries = {x['id']: x for x in common.read_json(e52.CODE51 / 'reference' / 'checkpoints49.json')}
    engine, r18 = e52.load_models(entries, records, e52.PROJECT_ROOT, torch, cv2)
    runners = {('r18', s): r for s, r in r18.items()}
    info34 = e56.r34_checkpoints(native, common.read_json)
    for s, v in info34.items():
        native.require(v['sha256'] == frozen['r34_checkpoints'][str(s)]['sha256'], f'ResNet34 seed {s} differs from frozen choice')
    runners.update(e56.load_r34(e52, torch, torch.device('cuda:0'), info34))
    needed = sorted(set(members))

    state = e52.new_state(); blk = {'max': [], 'gt': [], 'image': []}; notes = []
    started = time.perf_counter()
    with engine.gpu_lock(e52.PROJECT_ROOT):
        for i, row in enumerate(rows):
            rgb, gt = read_pair(row, cv2, native, notes)
            row['native_grid_tiles'] = len(native.boxes(row['original_width'], row['original_height']))
            passes = e52.predict_image(runners, rgb, needed)
            logits, score = e52.combine(passes, members); del passes
            e52.collect(state, row, logits, score, gt, T_PRI)
            _, mx, g, _, _ = e53.block_stats(inputs.stable_sigmoid(logits), (gt > 0).astype(np.float32), BLOCK)
            blk['max'].append(mx.astype(np.float16)); blk['gt'].append(g.astype(np.float16))
            blk['image'].append(np.full(len(mx), i, np.int32))
            if i == 0 or (i + 1) % 50 == 0 or i + 1 == len(rows):
                done = (time.perf_counter() - started) / 60
                print(f'{i+1}/{len(rows)} | {done:.1f} min | about {done/(i+1)*(len(rows)-i-1):.0f} min left', flush=True)
            if (i + 1) % 200 == 0: gc.collect(); torch.cuda.empty_cache()

    a = e52.arrays_of(state); blocks = {k: np.concatenate(v) for k, v in blk.items()}
    common.write_npz(folder / 'C_all6_flip4_v1_histograms.npz', a)
    np.savez_compressed(folder / 'C_all6_flip4_v1_blocks32.npz', **blocks)
    labels = a['labels']; tampered = labels == 1

    # ---- results (same metric code as the v2 Test) ----
    primary = evaluation.fixed_summary(a, T_PRI, rows)          # pixel @0.141 + detection @0.5 + subgroups
    by_threshold, ci = {}, {}
    for name, t in (('fixed_0.5', 0.5), ('primary_0.141', T_PRI), ('low_miss_0.072', T_LOW)):
        by_threshold[name] = {'all': common.threshold_metrics(a, t)}
        for kind in ('Copy-Move', 'Splicing'):
            sel = np.asarray([r['tamper_type'] in (kind, 'Authentic') for r in rows])
            by_threshold[name][kind] = common.threshold_metrics(subset(a, sel), t)
        ci[name] = bootstrap_ci(e52.per_image_f1(a, t), BOOTSTRAP)
    block = {'block32_0.175': e56.block_eval(blocks, labels, T_BLK), 'block32_0.5': e56.block_eval(blocks, labels, 0.5)}
    v1 = {'macro_f1_primary_0.141': primary['macro_f1'], 'macro_f1_fixed_0.5': primary['macro_f1_fixed0_5'],
          'macro_f1_low_miss_0.072': by_threshold['low_miss_0.072']['all']['macro_f1'],
          'macro_pixel_AP': primary['macro_pixel_AP_exact'], 'block32_F1_0.175': block['block32_0.175']['macro_block_F1'],
          'detection_AUC': primary['detection']['AUC'], 'detection_accuracy_0.5': primary['detection']['accuracy'],
          'Au_pixel_FP_rate_0.141': primary['Au_pixel_FP_rate']}
    comparison = [{'metric': k, 'CASIA_v2_Test': V2_TEST_REFERENCE[k], 'CASIA_v1': v1[k],
                   'difference_v1_minus_v2': v1[k] - V2_TEST_REFERENCE[k]} for k in V2_TEST_REFERENCE]

    common.write_csv(folder / 'per_image_metrics.csv', evaluation.per_image_rows(a, rows))
    common.write_csv(folder / 'comparison_v2_v1.csv', comparison)
    common.write_csv(folder / 'inventory_v1.csv', [{'filename': r['filename'], 'class': r['class'], 'tamper_type': r['tamper_type'],
                     'width': r['original_width'], 'height': r['original_height'],
                     'image': str(r['image_file'].relative_to(CASIA1_ROOT)), 'image_sha256': r['image_sha256'],
                     'mask': str(r['mask_file'].relative_to(CASIA1_ROOT)) if r['mask_file'] else '',
                     'mask_sha256': r.get('mask_sha256', '')} for r in rows])
    summary = {'status': f'V1_{MODE}_PASSED', 'dataset': 'CASIA v1.0 (Pham et al. 2019 ground truth)',
               'protocol': 'cross-dataset: trained on CASIA v2 only, tested on CASIA v1; thresholds frozen on CASIA v2 Validation',
               'config': frozen['config'], 'passes_per_image': len(members),
               'thresholds': {'pixel_fixed': 0.5, 'pixel_primary': T_PRI, 'pixel_low_miss': T_LOW, 'block32': T_BLK, 'detection': 0.5},
               'images': dict(Counter(r['tamper_type'] for r in rows)), 'images_total': len(rows),
               'excluded': excluded, 'non_binary_masks': notes,
               'pixel_primary_full_summary': primary, 'pixel_by_threshold': by_threshold,
               'macro_f1_bootstrap_CI95': ci, 'block32': block, 'comparison_v2_v1': comparison,
               'diagnostic_only_oracle_threshold_on_v1': oracle_diagnostic(a, common),
               'limitation': 'CASIA v1 and v2 share source photographs; v1 is not fully independent of the v2 training data',
               'thresholds_tuned_on_v1': False, 'weights_updated': False,
               'frozen_choice_sha256': sha256_bytes(FROZEN_FILE.read_bytes())}
    common.write_json(folder / 'summary.json', summary)

    print('\nCASIA v1 (cross-dataset, frozen v2 thresholds)')
    print(f"{'metric':26s} {'v2 Test':>9s} {'v1':>9s} {'diff':>9s}")
    for c in comparison:
        print(f"{c['metric']:26s} {c['CASIA_v2_Test']:9.4f} {c['CASIA_v1']:9.4f} {c['difference_v1_minus_v2']:+9.4f}")
    for name, m in by_threshold.items():
        print(f"{name:16s} F1 all {m['all']['macro_f1']:.4f} | CM {m['Copy-Move']['macro_f1']:.4f} | "
              f"Sp {m['Splicing']['macro_f1']:.4f} | zero {m['all']['zero_overlap']} | AuFP {m['all']['au_pixel_fp_rate']*100:.2f}%")
    d = primary['detection']
    print(f"detection @0.5: acc {d['accuracy']:.4f} | TP {d['TP']} FP {d['FP']} FN {d['FN']} TN {d['TN']}")
    print('excluded:', [x['file'] for x in excluded], '| non-binary masks:', [x['mask'] for x in notes])
    nxt = "now set MODE = 'FULL'" if MODE == 'SMOKE' else 'send summary.json and comparison_v2_v1.csv'
    print(f'STATUS = V1_{MODE}_PASSED | {nxt}', flush=True)


def main():
    folder = HERE / 'reports' / datetime.now().strftime(f'v1_{MODE}_%Y%m%d_%H%M%S'); folder.mkdir(parents=True)
    print('STAGE60 |', MODE, '| CASIA v1 cross-dataset test | frozen 6-model ensemble | no training | reports =', folder, flush=True)
    try:
        run(folder)
    except BaseException as error:
        (folder / 'failure.json').write_text(json.dumps({'status': f'V1_{MODE}_FAILED', 'error': str(error),
                                              'traceback': traceback.format_exc()}, indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'STATUS = V1_{MODE}_FAILED | see failure.json in', folder, flush=True)
        raise


if __name__ == '__main__':
    main()
