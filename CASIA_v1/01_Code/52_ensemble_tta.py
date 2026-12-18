"""IDLE/F5: Stage52 POST-HOC ensemble + flip TTA of the three frozen native RGB+SRM models.

No training. Weights are never changed. Reuses the exact stage51 modules (tiling,
stitching, metrics, read audit) from the Stage51_Evaluation_Code folder.

Order of use (change MODE only):
  1) MODE = 'SMOKE'       -> 16 Validation images, checks that everything runs (minutes)
  2) MODE = 'VALIDATION'  -> 1135 Validation images, compares 4 predeclared configurations,
                             picks the best by Validation macro F1 under the Au pixel FP cap 1%,
                             and freezes config + threshold to frozen_choice52.json
  3) MODE = 'TEST'        -> 2413 Test images, ONLY the frozen configuration at the frozen
                             threshold. One run only. Report it as a post-hoc experiment.

Predeclared configurations (raw logits are averaged, sigmoid after averaging, the same
rule stage51 uses for overlapping tiles):
  A_single2028        seed2028 only, no TTA (must reproduce the stage49/50 Validation numbers)
  B_single2028_flip4  seed2028, average of 4 flips (identity, horizontal, vertical, both)
  C_ensemble3         seeds 2026+2027+2028, no TTA
  D_ensemble3_flip4   seeds 2026+2027+2028 x 4 flips (12 passes)
Image detection: max tile logit per pass (stage51 rule), then mean over passes, then sigmoid.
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
MODE = 'TEST'   # 'SMOKE' -> 'VALIDATION' -> 'TEST'
CODE51 = Path(r'C:\Users\ASUS\OneDrive\Documents\فاينل\original\04_Approved_Networks_Original_20261025_171356_341199\Provenance\Stage51_Evaluation_Code')
PROJECT_ROOT = Path(r'C:\Users\ASUS\OneDrive\Documents\بري فاينل')   # contains 13_... and 39_... folders
BATCH_SIZE = 4
AU_FP_CAP = 0.01
BOOTSTRAP = 2000
# =======================

sys.path.insert(0, str(CODE51))
import native_inputs45 as native      # noqa: E402
import native46_inputs as inputs      # noqa: E402
import f1_tools_512 as tools          # noqa: E402
import common49 as common             # noqa: E402
import evaluation51 as evaluation     # noqa: E402

SEEDS = (2026, 2027, 2028)
FLIPS = ('id', 'h', 'v', 'hv')
CONFIGS = {
    'A_single2028':       [(2028, 'id')],
    'B_single2028_flip4': [(2028, f) for f in FLIPS],
    'C_ensemble3':        [(s, 'id') for s in SEEDS],
    'D_ensemble3_flip4':  [(s, f) for s in SEEDS for f in FLIPS],
}
REFERENCE_A = {'threshold': 0.122, 'macro_f1': 0.7636691221643878}   # frozen stage50 record, Validation


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module; spec.loader.exec_module(module)
    return module


def flip(array, kind):
    if kind == 'id': return array
    if kind == 'h': return np.ascontiguousarray(array[:, ::-1])
    if kind == 'v': return np.ascontiguousarray(array[::-1, :])
    if kind == 'hv': return np.ascontiguousarray(array[::-1, ::-1])
    raise ValueError(kind)


def infer_tiles(run_model, rgb):
    """Stage51 native rule, but returns raw stitched logits and raw max tile detection logit."""
    h, w = rgb.shape[:2]; grid = native.boxes(w, h); empty = np.zeros((h, w), np.uint8)
    tile_logits = []; det = []
    for start in range(0, len(grid), BATCH_SIZE):
        tuples = [native.make_patch(rgb, empty, b) for b in grid[start:start + BATCH_SIZE]]
        x = np.stack([p.transpose(2, 0, 1) for p, _, _ in tuples]).astype(np.float32) / 255
        valid = np.stack([v[None] for _, _, v in tuples]).astype(np.float32)
        values, scores = run_model(x, valid)
        native.require(np.isfinite(values).all() and np.isfinite(scores).all(), 'Nonfinite inference')
        tile_logits.extend(values); det.extend(np.asarray(scores).tolist())
    return native.stitch(w, h, grid, tile_logits), inputs.aggregate_detection(det)


def predict_image(runners, rgb, needed):
    """Returns {(seed, flip): (logits in original orientation, detection logit)}."""
    out = {}
    for seed, kind in needed:
        logits, score = infer_tiles(runners[seed], flip(rgb, kind))
        out[(seed, kind)] = (flip(logits, kind), score)   # flips are their own inverse
    return out


def combine(passes, members):
    logits = np.mean([passes[m][0] for m in members], axis=0).astype(np.float32)
    score = float(np.mean([passes[m][1] for m in members]))
    return logits, score


def new_state():
    return {k: [] for k in ('filenames', 'labels', 'pos_hist', 'neg_hist', 'detection_probability',
                            'exact_pixel_AP', 'counts_frozen', 'counts_fixed0_5', 'GT_pixels', 'original_pixel_count')}


def collect(state, row, logits, score, gt, threshold=None):
    truth = gt > 0; label = int(row['class'] == 'Tp')
    native.require(bool(truth.any()) == bool(label), 'GT/class inconsistency')
    probability = inputs.stable_sigmoid(logits)
    p, q = tools.histograms_for_image(probability, np.ones_like(truth), truth)
    state['filenames'].append(row['filename']); state['labels'].append(label)
    state['pos_hist'].append(p); state['neg_hist'].append(q)
    state['detection_probability'].append(float(inputs.stable_sigmoid(np.array([score]))[0]))
    state['exact_pixel_AP'].append(tools.exact_average_precision(logits.ravel(), truth.ravel()) if label else -1.)
    state['GT_pixels'].append(int(truth.sum())); state['original_pixel_count'].append(int(truth.size))
    if threshold is not None:
        state['counts_frozen'].append(evaluation.binary_counts(probability, truth, threshold))
        state['counts_fixed0_5'].append(evaluation.binary_counts(probability, truth, .5))


def arrays_of(state):
    out = {'filenames': np.asarray(state['filenames']), 'labels': np.asarray(state['labels'], np.int8),
           'pos_hist': np.stack(state['pos_hist']).astype(np.int32), 'neg_hist': np.stack(state['neg_hist']).astype(np.int32),
           'detection_probability': np.asarray(state['detection_probability'], np.float32),
           'exact_pixel_AP': np.asarray(state['exact_pixel_AP'], np.float64),
           'GT_pixels': np.asarray(state['GT_pixels'], np.int64),
           'original_pixel_count': np.asarray(state['original_pixel_count'], np.int64)}
    if state['counts_frozen']:
        out['counts_frozen'] = np.asarray(state['counts_frozen'], np.int64)
        out['counts_fixed0_5'] = np.asarray(state['counts_fixed0_5'], np.int64)
    return out


def per_image_f1(arrays, threshold):
    k = round(float(threshold) * 1000)
    pos = arrays['pos_hist'].astype(np.int64); neg = arrays['neg_hist'].astype(np.int64)
    gt = pos.sum(1); tp = pos[:, k:].sum(1); fp = neg[:, k:].sum(1)
    f1 = 2 * tp / np.maximum(gt + tp + fp, 1)
    return f1[arrays['labels'] == 1]


def paired_bootstrap(a, b, n, seed=52):
    rng = np.random.default_rng(seed); d = b - a; idx = rng.integers(0, len(d), (n, len(d)))
    means = d[idx].mean(1)
    return {'mean_difference': float(d.mean()), 'CI95_low': float(np.percentile(means, 2.5)),
            'CI95_high': float(np.percentile(means, 97.5)), 'images_improved': int((d > 1e-9).sum()),
            'images_worse': int((d < -1e-9).sum()), 'resampling': 'tampered images, iid (not cluster)'}


def load_models(entries, records, root, torch, cv2):
    engine = module_at('engineering46_for52', CODE51 / '46_verify_native_networks.py')
    old49 = module_at('frozen49_for52', CODE51 / 'frozen49_inference.py')
    reference = common.read_json(CODE51 / 'reference' / 'stage39_seed2028_summary.json')
    device = old49.setup_cuda(torch); engine.source_modules(root, reference)
    runners = {}
    for seed in SEEDS:
        key = f'native_rgb_srm_seed{seed}'; entry = entries[key]; record = records[key]
        path = Path(record['checkpoint'])
        native.require(path.is_file(), 'Checkpoint not found: ' + str(path))
        native.require(native.sha256(path) == record['checkpoint_sha256'] == entry['checkpoint_sha256'],
                       'Checkpoint changed: ' + key)
        model = old49.build_frozen_model(entry, {'checkpoint': path}, torch, device)

        def run(x, valid, model=model):
            with torch.inference_mode():
                out = model(torch.from_numpy(x).to(device), torch.from_numpy(valid).to(device))
                return (out['mask_logits'][:, 0].float().cpu().numpy(),
                        out['detection_logits'].float().cpu().numpy())
        runners[seed] = run
        print('Loaded frozen', key, '| epoch', entry['best_epoch'], flush=True)
    return engine, runners


def run(folder):
    import cv2
    import torch
    native.require(MODE in ('SMOKE', 'VALIDATION', 'TEST'), "MODE must be 'SMOKE', 'VALIDATION' or 'TEST'")
    root = PROJECT_ROOT
    native.require((root / '13_ResNet18_Baseline_512/resnet18_baseline_512.py').is_file() and
                   (root / '39_ResNet18_RGB_SRM_Recipe_512/resnet18_srm38.py').is_file(),
                   'PROJECT_ROOT must contain 13_ResNet18_Baseline_512 and 39_ResNet18_RGB_SRM_Recipe_512')
    policy = common.read_json(CODE51 / 'reference' / 'approved_frozen_policy50.json')
    records = {r['entry_id']: r for r in policy['all12_policies']}
    entries = {e['id']: e for e in common.read_json(CODE51 / 'reference' / 'checkpoints49.json')}

    frozen = None
    if MODE == 'TEST':
        choices = sorted((HERE / 'reports').glob('ens52_VALIDATION_*/frozen_choice52.json'), reverse=True)
        native.require(bool(choices), "Run MODE='VALIDATION' first. No Test pixels were read")
        frozen = common.read_json(choices[0])
        for file in (HERE / 'reports').glob('ens52_TEST_*/summary.json'):
            if common.read_json(file).get('status') == 'ENS52_TEST_PASSED':
                raise RuntimeError('Post-hoc Test evaluation already done: ' + str(file.parent))
        configs = {frozen['config']: CONFIGS[frozen['config']]}
    else:
        configs = CONFIGS

    engine, runners = load_models(entries, records, root, torch, cv2)
    split = 'test' if MODE == 'TEST' else 'validation'
    rows = evaluation.evaluation_inventory(
        native.read_csv(engine.ORIGINAL_DATASET / 'split_manifest.csv'),
        native.read_csv(engine.ORIGINAL_DATASET / 'materialized_manifest_original.csv'),
        native.read_csv(engine.GEOMETRY_CSV), native.read_csv(engine.ORIGINAL_DATASET / 'reports/file_checksums.csv'),
        native.read_csv(engine.PROCESSED_DATASET / 'materialized_manifest_512.csv'), split)
    if MODE == 'SMOKE': rows = common.select_smoke(rows)
    print(MODE, '|', split, 'images =', len(rows), '| configs =', list(configs), flush=True)

    audit_dir = folder / 'read_audit'; audit_dir.mkdir()
    audit = evaluation.SplitReadAudit(rows, engine.ORIGINAL_DATASET, engine.PROCESSED_DATASET, audit_dir, split)
    try:
        dataset = evaluation.EvaluationDataset(rows, audit, engine.ORIGINAL_DATASET, engine.PROCESSED_DATASET, None, cv2)
        needed = sorted({m for members in configs.values() for m in members})
        threshold = frozen['threshold'] if frozen else None
        states = {name: new_state() for name in configs}
        started = time.perf_counter()
        with engine.gpu_lock(root):
            for i in range(len(rows)):
                row, rgb, gt = dataset[i]
                passes = predict_image(runners, rgb, needed)
                for name, members in configs.items():
                    logits, score = combine(passes, members)
                    collect(states[name], row, logits, score, gt, threshold)
                del passes
                if i == 0 or (i + 1) % 50 == 0 or i + 1 == len(rows):
                    done = (time.perf_counter() - started) / 60
                    print(f'{i+1}/{len(rows)} | {done:.1f} min | about {done/(i+1)*(len(rows)-i-1):.0f} min left', flush=True)
                if (i + 1) % 200 == 0: gc.collect(); torch.cuda.empty_cache()
        native.require(not audit.blocked, 'Unexpected pixel read attempt')
        audit_summary = audit.summary()
    finally:
        audit.close()

    arrays = {name: arrays_of(s) for name, s in states.items()}
    for name, a in arrays.items(): common.write_npz(folder / f'{name}_histograms.npz', a)

    if MODE == 'SMOKE':
        out = {name: common.threshold_metrics(a, REFERENCE_A['threshold']) for name, a in arrays.items()}
        common.write_json(folder / 'summary.json', {'status': 'ENS52_SMOKE_PASSED', 'images': len(rows),
                          'metrics_at_0.122_smoke_only': out, 'read_audit': audit_summary, 'weights_updated': False})
        for name, m in out.items(): print(f"{name:20s} smoke macro F1 at 0.122 = {m['macro_f1']:.4f}")
        print("STATUS = ENS52_SMOKE_PASSED | now set MODE = 'VALIDATION'", flush=True)
        return

    if MODE == 'VALIDATION':
        results = {}
        for name, a in arrays.items():
            ap = float(a['exact_pixel_AP'][a['labels'] == 1].mean())
            results[name] = common.summarise(a, ap)
        regression = abs(common.threshold_metrics(arrays['A_single2028'], REFERENCE_A['threshold'])['macro_f1']
                         - REFERENCE_A['macro_f1'])
        native.require(regression <= 5e-4, f'Config A does not reproduce the frozen Validation F1 (diff {regression:.5f})')
        table = []
        for name, r in results.items():
            table.append({'config': name, 'passes': len(CONFIGS[name]), 'threshold': r['threshold_constrained'],
                          'macro_f1': r['macro_f1_constrained'], 'macro_f1_at0_5': r['macro_f1_fixed'],
                          'macro_iou': r['macro_iou'], 'micro_f1': r['micro_f1'], 'macro_pixel_AP': r['macro_ap'],
                          'detection_AUC': r['detection_auc'], 'Au_pixel_FP': r['au_pixel_fp_rate'],
                          'zero_overlap': r['zero_overlap'], 'Au_any_mask_images': r['Au_any_mask_images']})
        best = max(table, key=lambda t: t['macro_f1'])
        base = per_image_f1(arrays['A_single2028'], results['A_single2028']['threshold_constrained'])
        paired = {n: paired_bootstrap(base, per_image_f1(arrays[n], results[n]['threshold_constrained']), BOOTSTRAP)
                  for n in results if n != 'A_single2028'}
        choice = {'config': best['config'], 'members': CONFIGS[best['config']], 'threshold': best['threshold'],
                  'selected_on': 'Validation 1135, best macro F1 under Au pixel FP cap 1%',
                  'Validation_macro_f1': best['macro_f1'], 'post_hoc': True,
                  'note': 'Test was already opened by stage51; this choice is post-hoc and must be reported as such'}
        common.write_csv(folder / 'comparison52.csv', table)
        common.write_json(folder / 'frozen_choice52.json', choice)
        common.write_json(folder / 'summary.json', {'status': 'ENS52_VALIDATION_PASSED', 'images': len(rows),
                          'comparison': table, 'paired_vs_A_bootstrap': paired, 'frozen_choice': choice,
                          'config_A_regression_abs_diff': regression, 'full_results': results,
                          'read_audit': audit_summary, 'weights_updated': False, 'Test_pixels_read': 0})
        print('\nconfig               threshold  macroF1  AP      AUC     AuFP     zero')
        for t in table:
            print(f"{t['config']:20s} {t['threshold']:.3f}     {t['macro_f1']:.4f}   {t['macro_pixel_AP']:.4f}  "
                  f"{t['detection_AUC']:.4f}  {t['Au_pixel_FP']*100:.3f}%  {t['zero_overlap']}")
        for n, p in paired.items():
            print(f"{n} minus A: {p['mean_difference']:+.4f} (95% CI {p['CI95_low']:+.4f} to {p['CI95_high']:+.4f})")
        print('\nFROZEN CHOICE =', best['config'], '| threshold =', best['threshold'], flush=True)
        print("STATUS = ENS52_VALIDATION_PASSED | send summary.json and comparison52.csv", flush=True)
        return

    # TEST: exactly the frozen choice at the frozen threshold, stage51 metric code
    name = frozen['config']; a = arrays[name]
    native.require(len(rows) == 2413, 'Wrong Test inventory')
    result = evaluation.fixed_summary(a, frozen['threshold'], rows)
    common.write_csv(folder / 'per_image_metrics.csv', evaluation.per_image_rows(a, rows))
    common.write_json(folder / 'summary.json', {'status': 'ENS52_TEST_PASSED', 'post_hoc': True,
                      'config': name, 'threshold_frozen_on_Validation': frozen['threshold'], 'metrics': result,
                      'stage51_reference_single_display_model': {'entry': 'native_rgb_srm_seed2028', 'macro_f1': 0.7515},
                      'stage51_reference_mean_of_3': {'macro_f1': 0.7550, 'sample_SD': 0.0081},
                      'read_audit': audit_summary, 'weights_updated': False, 'thresholds_tuned_on_Test': False})
    print(f"TEST {name} | macro F1 = {result['macro_f1']:.4f} | AP = {result['macro_pixel_AP_exact']:.4f} | "
          f"AUC = {result['detection']['AUC']:.4f} | zero overlap = {result['zero_overlap']}", flush=True)
    print('STATUS = ENS52_TEST_PASSED | send summary.json', flush=True)


def main():
    folder = HERE / 'reports' / datetime.now().strftime(f'ens52_{MODE}_%Y%m%d_%H%M%S'); folder.mkdir(parents=True)
    print('STAGE52 |', MODE, '| post-hoc ensemble + flip TTA | no training | reports =', folder, flush=True)
    try:
        run(folder)
    except BaseException as error:
        common.write_json(folder / 'failure.json', {'status': 'ENS52_FAILED', 'error': str(error),
                                                    'traceback': traceback.format_exc()})
        print('STATUS = ENS52_FAILED | see failure.json in', folder, flush=True)
        raise


if __name__ == '__main__':
    main()
