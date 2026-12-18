"""IDLE/F5: Stage63 - Is JPEG compression a cause of the weak CASIA v1 result?  (diagnostic, no training)

Part A (CPU): estimate the JPEG quality of every CASIA v1 image from its quantization table
              (mean of the luminance table versus the standard libjpeg table -> estimated quality Q).
Part B (GPU): re-compress every CASIA v2 VALIDATION image in memory at JPEG quality 95 / 85 / 75 / 65
              (no file is written) and measure how much two single models lose:
                casia_only : native_rgb_srm_seed2026 (CASIA v2 Train)              thr 0.213
                joint      : joint_r18_seed2026_FULL (CASIA v2 + IMD2020 Train)    thr from its CASIA v2 Validation
              Same masks, same thresholds, no TTA. Also split by the original file format (TIF vs JPG).
Uses only CASIA v2 Validation and CASIA v1 file headers. CASIA v2 Test is never read. CASIA v1 pixels are
not used for any metric here. Nothing is tuned. No weights change.

Predeclared reading of the result (2026-11-10, before any number was seen):
  If casia_only loses >= 0.10 macro F1 at the quality closest to the CASIA v1 median, JPEG compression is a
  major cause of the CASIA v1 drop, and a JPEG-augmentation training run is justified.
  If it loses < 0.05, compression is a minor cause and JPEG augmentation is unlikely to help much.

Order : MODE = 'SMOKE' (16 images) -> MODE = 'FULL' (1135 Validation images x 5 conditions x 2 models).
Run it ONLY when no training is running on the GPU.
"""
from collections import Counter
from datetime import datetime
from pathlib import Path
import gc
import importlib.util
import json
import sys
import time
import traceback
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent

# ======================= SETTINGS
MODE = 'FULL'  # 'SMOKE' -> 'FULL'
STAGE60 = Path(r'C:\Users\ASUS\OneDrive\Pictures\CASIA v1بري فاينل\2-evaluation\60_casia_v1_cross_dataset.py')
STAGE62 = Path(r'C:\Users\ASUS\OneDrive\Pictures\CASIA v1بري فاينل\4-joint\62_casia_v1_joint_vs_single.py')
QUALITIES = (95, 85, 75, 65)
# =======================

CONDITIONS = ('original',) + tuple(f'Q{q}' for q in QUALITIES)
ARMS = ('casia_only', 'joint')
STD_LUMA = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
                     14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
                     18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
                     49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], np.float64)


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module; spec.loader.exec_module(module)
    return module


def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def estimate_quality(path):
    """libjpeg-style quality from the mean of the luminance table (order independent). None if not JPEG."""
    from PIL import Image
    with Image.open(path) as im:
        if im.format != 'JPEG' or not getattr(im, 'quantization', None): return None
        table = np.asarray(im.quantization[0], np.float64)
    scale = 100.0 * table.mean() / STD_LUMA.mean()
    q = (200.0 - scale) / 2.0 if scale <= 100 else 5000.0 / scale
    return int(round(min(100, max(1, q))))


def part_a(s60, native):
    rows, _ = s60.build_inventory(native)
    by_type = {}
    for r in rows:
        q = estimate_quality(r['image_file'])
        by_type.setdefault(r['tamper_type'], []).append(q)
    out = {}
    for kind, qs in by_type.items():
        v = np.asarray([q for q in qs if q is not None], np.float64)
        out[kind] = {'images': len(qs), 'not_jpeg': int(sum(q is None for q in qs)),
                     'median_Q': float(np.median(v)) if len(v) else None,
                     'p10_Q': float(np.percentile(v, 10)) if len(v) else None,
                     'p90_Q': float(np.percentile(v, 90)) if len(v) else None,
                     'histogram': dict(sorted(Counter(int(x) for x in v).items()))}
    allq = np.asarray([q for qs in by_type.values() for q in qs if q is not None], np.float64)
    out['all'] = {'median_Q': float(np.median(allq)), 'p10_Q': float(np.percentile(allq, 10)),
                  'p90_Q': float(np.percentile(allq, 90))}
    return out


def recompress(rgb, quality, cv2):
    ok, buf = cv2.imencode('.jpg', np.ascontiguousarray(rgb[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok: raise RuntimeError('JPEG encode failed')
    return np.ascontiguousarray(cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1])


def subset(arrays, selected):
    n = len(arrays['labels'])
    return {k: v[selected] for k, v in arrays.items() if hasattr(v, '__len__') and len(v) == n}


def run(folder):
    import cv2
    import torch
    s60 = module_at('stage60_for63', STAGE60)
    s62 = module_at('stage62_for63', STAGE62)
    e52 = module_at('ens52_for63', s60.CODE_DIR / '52_ensemble_tta.py')
    native, evaluation, common = e52.native, e52.evaluation, e52.common
    require = native.require
    require(MODE in ('SMOKE', 'FULL'), "MODE must be 'SMOKE' or 'FULL'")

    print('Part A: estimating the JPEG quality of CASIA v1 images (CPU) ...', flush=True)
    quality_v1 = part_a(s60, native)
    print('CASIA v1 estimated JPEG quality:', json.dumps(quality_v1['all']), flush=True)

    # ---- models (same loaders and checks as stage62)
    joint_s = read_json(s62.JOINT_REPORT)
    require(joint_s['status'] == 'JOINT_FULL_PASSED' and joint_s['freeze_policy']['valid'], 'Joint run not valid')
    thresholds = {'casia_only': s62.CASIA_ONLY_THRESHOLD,
                  'joint': float(joint_s['freeze_policy']['thresholds_single_model']['CASIA'])}
    policy = common.read_json(e52.CODE51 / 'reference' / 'approved_frozen_policy50.json')
    records = {r['entry_id']: r for r in policy['all12_policies']}
    entries = {x['id']: x for x in common.read_json(e52.CODE51 / 'reference' / 'checkpoints49.json')}
    engine, r18 = e52.load_models(entries, records, e52.PROJECT_ROOT, torch, cv2)
    device = torch.device('cuda:0')
    runners = {'casia_only': r18[2026]}
    runners['joint'], ep_j = s62.load_own_r18(s62.JOINT_CKPT, joint_s['freeze_policy']['checkpoint_sha256'], torch, device, require)

    # ---- CASIA v2 Validation only (stage51 inventory + read audit; Test rows never listed)
    rows = evaluation.evaluation_inventory(
        native.read_csv(engine.ORIGINAL_DATASET / 'split_manifest.csv'),
        native.read_csv(engine.ORIGINAL_DATASET / 'materialized_manifest_original.csv'),
        native.read_csv(engine.GEOMETRY_CSV), native.read_csv(engine.ORIGINAL_DATASET / 'reports/file_checksums.csv'),
        native.read_csv(engine.PROCESSED_DATASET / 'materialized_manifest_512.csv'), 'validation')
    if MODE == 'SMOKE': rows = common.select_smoke(rows)
    print(f'Part B: {MODE} | CASIA v2 Validation images = {len(rows)} | conditions = {CONDITIONS} | models = {ARMS}', flush=True)

    audit_dir = folder / 'read_audit'; audit_dir.mkdir()
    audit = evaluation.SplitReadAudit(rows, engine.ORIGINAL_DATASET, engine.PROCESSED_DATASET, audit_dir, 'validation')
    states = {(a, c): e52.new_state() for a in ARMS for c in CONDITIONS}
    try:
        dataset = evaluation.EvaluationDataset(rows, audit, engine.ORIGINAL_DATASET, engine.PROCESSED_DATASET, None, cv2)
        started = time.perf_counter()
        with engine.gpu_lock(e52.PROJECT_ROOT):
            for i in range(len(rows)):
                row, rgb, gt = dataset[i]
                for c in CONDITIONS:
                    image = rgb if c == 'original' else recompress(rgb, int(c[1:]), cv2)
                    for a in ARMS:
                        logits, score = e52.infer_tiles(runners[a], image)
                        e52.collect(states[(a, c)], row, logits, score, gt, thresholds[a])
                if i == 0 or (i + 1) % 50 == 0 or i + 1 == len(rows):
                    done = (time.perf_counter() - started) / 60
                    print(f'{i+1}/{len(rows)} | {done:.1f} min | about {done/(i+1)*(len(rows)-i-1):.0f} min left', flush=True)
                if (i + 1) % 200 == 0: gc.collect(); torch.cuda.empty_cache()
        require(not audit.blocked, 'Unexpected pixel read attempt')
        audit_summary = audit.summary()
    finally:
        audit.close()

    fmt = np.asarray([Path(r['filename']).suffix.lower().lstrip('.') for r in rows])
    cls = np.asarray([r['class'] for r in rows])
    table = []
    for a in ARMS:
        base = None
        for c in CONDITIONS:
            arr = e52.arrays_of(states[(a, c)]); t = thresholds[a]
            common.write_npz(folder / f'{a}_{c}_histograms.npz', arr)
            m = common.threshold_metrics(arr, t)
            ap = float(arr['exact_pixel_AP'][arr['labels'] == 1].mean())
            auc = common.summarise(arr, ap)['detection_auc']
            rec = {'model': a, 'condition': c, 'threshold': t, 'macro_f1': m['macro_f1'], 'macro_AP': ap,
                   'detection_AUC': auc, 'zero_overlap': m['zero_overlap'], 'Au_pixel_FP': m['au_pixel_fp_rate']}
            for f in ('tif', 'jpg'):
                sel = (cls == 'Au') | ((cls == 'Tp') & (fmt == f))
                if ((cls == 'Tp') & (fmt == f)).sum() >= 2:
                    rec[f'macro_f1_Tp_{f}'] = common.threshold_metrics(subset(arr, sel), t)['macro_f1']
            if c == 'original': base = rec['macro_f1']
            rec['drop_vs_original'] = rec['macro_f1'] - base
            table.append(rec)

    median_q = quality_v1['all']['median_Q']
    closest = min(QUALITIES, key=lambda q: abs(q - median_q))
    drop = next(r['drop_vs_original'] for r in table if r['model'] == 'casia_only' and r['condition'] == f'Q{closest}')
    verdict = ('MAJOR cause: JPEG augmentation is justified' if drop <= -0.10 else
               'MINOR cause: JPEG augmentation unlikely to help much' if drop > -0.05 else
               'MODERATE cause: JPEG augmentation may help')
    common.write_csv(folder / 'jpeg_sensitivity63.csv', table)
    common.write_json(folder / 'summary.json', {
        'status': f'JPEG63_{MODE}_PASSED', 'casia_v1_estimated_quality': quality_v1,
        'qualities_tested': QUALITIES, 'thresholds': thresholds, 'joint_epoch': ep_j, 'table': table,
        'closest_quality_to_v1_median': closest, 'casia_only_drop_at_that_quality': drop,
        'predeclared_verdict': verdict if MODE == 'FULL' else 'SMOKE - no verdict',
        'read_audit': audit_summary, 'Test_pixels_read': 0, 'weights_updated': False, 'tuned_on_anything': False})

    print(f"\nCASIA v1 estimated JPEG quality: median {median_q:.0f} (10-90%: {quality_v1['all']['p10_Q']:.0f}-{quality_v1['all']['p90_Q']:.0f})")
    print(f"{'model':11s} {'cond':9s} {'F1':>7s} {'drop':>7s} {'TpTIF':>7s} {'TpJPG':>7s} {'AP':>7s} {'AUC':>7s}")
    for r in table:
        print(f"{r['model']:11s} {r['condition']:9s} {r['macro_f1']:7.4f} {r['drop_vs_original']:+7.4f} "
              f"{r.get('macro_f1_Tp_tif', float('nan')):7.4f} {r.get('macro_f1_Tp_jpg', float('nan')):7.4f} "
              f"{r['macro_AP']:7.4f} {r['detection_AUC']:7.4f}")
    if MODE == 'FULL': print(f'\nVERDICT (predeclared rule, Q{closest}, casia_only drop {drop:+.4f}): {verdict}')
    nxt = "now set MODE = 'FULL'" if MODE == 'SMOKE' else 'send summary.json and jpeg_sensitivity63.csv'
    print(f'STATUS = JPEG63_{MODE}_PASSED | {nxt}', flush=True)


def main():
    folder = HERE / 'reports' / datetime.now().strftime(f'jpeg63_{MODE}_%Y%m%d_%H%M%S'); folder.mkdir(parents=True)
    print('STAGE63 |', MODE, '| JPEG sensitivity on CASIA v2 Validation + CASIA v1 quality estimate | no training | reports =',
          folder, flush=True)
    try:
        run(folder)
    except BaseException as error:
        (folder / 'failure.json').write_text(json.dumps({'status': f'JPEG63_{MODE}_FAILED', 'error': str(error),
                                              'traceback': traceback.format_exc()}, indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'STATUS = JPEG63_{MODE}_FAILED | see failure.json in', folder, flush=True)
        raise


if __name__ == '__main__':
    main()
