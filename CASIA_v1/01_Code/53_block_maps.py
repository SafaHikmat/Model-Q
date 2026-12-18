"""IDLE/F5: Stage53 block-level maps of the frozen stage52 ensemble (D = 3 native RGB+SRM seeds x 4 flips).

No training, no threshold choice here. For every image it saves, per block size (8, 16, 32, 64 px):
  - block_score   = mean ensemble probability inside the block
  - block_max     = max ensemble probability inside the block
  - gt_fraction   = fraction of GT-tampered pixels inside the block
Thresholds are chosen later from the Validation file only, then applied once to Test.

Put this file in the SAME folder as 52_ensemble_tta.py.
Order:  MODE = 'SMOKE'  ->  'VALIDATION'  ->  (send Validation file, wait for frozen thresholds)  ->  'TEST'
"""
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
MODE = 'TEST'  # 'SMOKE' -> 'VALIDATION' -> 'TEST'
BLOCK_SIZES = (8, 16, 32, 64)
CONFIG = 'D_ensemble3_flip4'
# =======================


def load52():
    path = HERE / '52_ensemble_tta.py'
    if not path.is_file(): raise FileNotFoundError('Put 53_block_maps.py next to 52_ensemble_tta.py')
    spec = importlib.util.spec_from_file_location('ens52_for53', path)
    module = importlib.util.module_from_spec(spec); sys.modules['ens52_for53'] = module
    spec.loader.exec_module(module)
    return module


def block_stats(prob, truth, b):
    """Partial edge blocks are kept; statistics use only real image pixels."""
    h, w = prob.shape; nh, nw = -(-h // b), -(-w // b)
    P = np.zeros((nh * b, nw * b), np.float32); P[:h, :w] = prob
    G = np.zeros((nh * b, nw * b), np.float32); G[:h, :w] = truth
    V = np.zeros((nh * b, nw * b), np.float32); V[:h, :w] = 1
    M = np.full((nh * b, nw * b), -1, np.float32); M[:h, :w] = prob
    r = lambda a: a.reshape(nh, b, nw, b)
    count = r(V).sum((1, 3))
    return (r(P).sum((1, 3)) / count).ravel(), r(M).max((1, 3)).ravel(), (r(G).sum((1, 3)) / count).ravel(), nh, nw


def run(folder, e):
    import cv2
    import torch
    native, evaluation, common, inputs = e.native, e.evaluation, e.common, e.inputs
    native.require(MODE in ('SMOKE', 'VALIDATION', 'TEST'), "MODE must be 'SMOKE', 'VALIDATION' or 'TEST'")
    if MODE == 'TEST':
        native.require(any((HERE / 'reports').glob('blocks53_VALIDATION_*/block_maps.npz')),
                       "Run MODE='VALIDATION' first. No Test pixels were read")
        native.require(any((HERE / 'reports').glob('ens52_TEST_*/summary.json')), 'Stage52 TEST must exist')
    policy = common.read_json(e.CODE51 / 'reference' / 'approved_frozen_policy50.json')
    records = {r['entry_id']: r for r in policy['all12_policies']}
    entries = {x['id']: x for x in common.read_json(e.CODE51 / 'reference' / 'checkpoints49.json')}
    engine, runners = e.load_models(entries, records, e.PROJECT_ROOT, torch, cv2)
    split = 'test' if MODE == 'TEST' else 'validation'
    rows = evaluation.evaluation_inventory(
        native.read_csv(engine.ORIGINAL_DATASET / 'split_manifest.csv'),
        native.read_csv(engine.ORIGINAL_DATASET / 'materialized_manifest_original.csv'),
        native.read_csv(engine.GEOMETRY_CSV), native.read_csv(engine.ORIGINAL_DATASET / 'reports/file_checksums.csv'),
        native.read_csv(engine.PROCESSED_DATASET / 'materialized_manifest_512.csv'), split)
    if MODE == 'SMOKE': rows = common.select_smoke(rows)
    members = e.CONFIGS[CONFIG]
    print(MODE, '|', split, 'images =', len(rows), '| config =', CONFIG, '| blocks =', BLOCK_SIZES, flush=True)

    audit_dir = folder / 'read_audit'; audit_dir.mkdir()
    audit = evaluation.SplitReadAudit(rows, engine.ORIGINAL_DATASET, engine.PROCESSED_DATASET, audit_dir, split)
    out = {b: {'score': [], 'max': [], 'gt': [], 'image': []} for b in BLOCK_SIZES}
    meta = {'filenames': [], 'labels': [], 'tamper_type': [], 'width': [], 'height': [], 'detection_probability': []}
    grids = {b: [] for b in BLOCK_SIZES}
    try:
        dataset = evaluation.EvaluationDataset(rows, audit, engine.ORIGINAL_DATASET, engine.PROCESSED_DATASET, None, cv2)
        started = time.perf_counter()
        with engine.gpu_lock(e.PROJECT_ROOT):
            for i in range(len(rows)):
                row, rgb, gt = dataset[i]
                passes = e.predict_image(runners, rgb, sorted(set(members)))
                logits, score = e.combine(passes, members); del passes
                prob = inputs.stable_sigmoid(logits); truth = (gt > 0).astype(np.float32)
                meta['filenames'].append(row['filename']); meta['labels'].append(int(row['class'] == 'Tp'))
                meta['tamper_type'].append(row['tamper_type']); meta['width'].append(prob.shape[1]); meta['height'].append(prob.shape[0])
                meta['detection_probability'].append(float(inputs.stable_sigmoid(np.array([score]))[0]))
                for b in BLOCK_SIZES:
                    s, m, g, nh, nw = block_stats(prob, truth, b)
                    out[b]['score'].append(s.astype(np.float16)); out[b]['max'].append(m.astype(np.float16))
                    out[b]['gt'].append(g.astype(np.float16)); out[b]['image'].append(np.full(len(s), i, np.int32))
                    grids[b].append((nh, nw))
                if i == 0 or (i + 1) % 50 == 0 or i + 1 == len(rows):
                    done = (time.perf_counter() - started) / 60
                    print(f'{i+1}/{len(rows)} | {done:.1f} min | about {done/(i+1)*(len(rows)-i-1):.0f} min left', flush=True)
                if (i + 1) % 200 == 0: gc.collect(); torch.cuda.empty_cache()
        native.require(not audit.blocked, 'Unexpected pixel read attempt')
        audit_summary = audit.summary()
    finally:
        audit.close()

    arrays = {'filenames': np.asarray(meta['filenames']), 'labels': np.asarray(meta['labels'], np.int8),
              'tamper_type': np.asarray(meta['tamper_type']), 'width': np.asarray(meta['width'], np.int32),
              'height': np.asarray(meta['height'], np.int32),
              'detection_probability': np.asarray(meta['detection_probability'], np.float32)}
    for b in BLOCK_SIZES:
        for k in ('score', 'max', 'gt', 'image'):
            arrays[f'b{b}_{k}'] = np.concatenate(out[b][k])
        arrays[f'b{b}_grid'] = np.asarray(grids[b], np.int32)
    np.savez_compressed(folder / 'block_maps.npz', **arrays)
    size_mb = (folder / 'block_maps.npz').stat().st_size / 1024 / 1024
    common.write_json(folder / 'summary.json', {'status': f'BLOCKS53_{MODE}_PASSED', 'split': split, 'images': len(rows),
                      'config': CONFIG, 'block_sizes': list(BLOCK_SIZES), 'file': 'block_maps.npz',
                      'file_MB': round(size_mb, 2), 'thresholds_chosen_here': False,
                      'read_audit': audit_summary, 'weights_updated': False})
    print(f'STATUS = BLOCKS53_{MODE}_PASSED | block_maps.npz = {size_mb:.1f} MB | send block_maps.npz', flush=True)


def main():
    folder = HERE / 'reports' / datetime.now().strftime(f'blocks53_{MODE}_%Y%m%d_%H%M%S'); folder.mkdir(parents=True)
    print('STAGE53 |', MODE, '| block maps of frozen ensemble D | no training | reports =', folder, flush=True)
    e = load52()
    try:
        run(folder, e)
    except BaseException as error:
        (folder / 'failure.json').write_text(json.dumps({'status': 'BLOCKS53_FAILED', 'error': str(error),
                                              'traceback': traceback.format_exc()}, indent=2), encoding='utf-8')
        print('STATUS = BLOCKS53_FAILED | see failure.json in', folder, flush=True)
        raise


if __name__ == '__main__':
    main()
