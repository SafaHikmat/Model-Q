"""IDLE/F5: Stage56 - choose the final ensemble on Validation, then ONE Test run.

Predeclared (2026-11-05, before any Stage56 number was seen):
  A_R18x3_flip4   ResNet18+SRM seeds 2026/2027/2028 x 4 flips  (= stage52 D, must reproduce 0.7860)
  B_R34x3_flip4   ResNet34+SRM seeds 2026/2027/2028 x 4 flips
  C_all6_flip4    all six models x 4 flips (24 passes)
Rule: pick the config with the highest Validation macro pixel F1 under the Au pixel FP cap 1%.
Two thresholds are frozen for it on Validation:
  primary  = threshold of the best Validation macro F1
  low_miss = lowest threshold whose Validation macro F1 is within 0.002 of the best (fewer missed images)
Block level (32x32, block score = max probability, block tampered if it holds any GT pixel):
  threshold = best Validation macro block F1 under Au block FP <= 1%.
Single-model configs are computed only as reproduction checks.
No training. No weights change. Test is read once, only in MODE='TEST'.

Put this file in the SAME folder as 52_ensemble_tta.py and 53_block_maps.py.
Order: MODE='SMOKE' -> 'VALIDATION' -> 'TEST'.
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
R34_FOLDER = Path(r'C:\Users\ASUS\OneDrive\Documents\بري فاينل\55_ResNet34_SRM')
# =======================

SEEDS = (2026, 2027, 2028)
FLIPS = ('id', 'h', 'v', 'hv')
R18 = [('r18', s) for s in SEEDS]
R34 = [('r34', s) for s in SEEDS]
CONFIGS = {
    'A_R18x3_flip4': [(m, f) for m in R18 for f in FLIPS],
    'B_R34x3_flip4': [(m, f) for m in R34 for f in FLIPS],
    'C_all6_flip4': [(m, f) for m in R18 + R34 for f in FLIPS],
}
CHECKS = {f'single_{e}_{s}': [((e, s), 'id')] for e, s in R18 + R34}
EXPECTED = {'A_R18x3_flip4': 0.7859694623889121,
            'single_r18_2026': 0.757068308478733, 'single_r18_2027': 0.752994978127073,
            'single_r18_2028': 0.7636691221643878, 'single_r34_2026': 0.7558057327768694,
            'single_r34_2027': 0.7559237413064309, 'single_r34_2028': 0.7849500686559145}
LOW_MISS_TOLERANCE = 0.002
BLOCK = 32
BOOTSTRAP = 2000


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module; spec.loader.exec_module(module)
    return module


def r34_checkpoints(native, read_json):
    found = {}
    for session in sorted((R34_FOLDER / 'reports').glob('r34_FULL_*/session.json')):
        cfg = read_json(session)['config']; arm = session.parent / 'rgb_srm34'
        if not (arm / 'summary.json').is_file(): continue
        summary = read_json(arm / 'summary.json')
        if summary.get('status') != 'NATIVE47_ARM_FULL_EXECUTION_PASSED': continue
        ckpt = arm / 'best_checkpoint.pt'
        native.require(native.sha256(ckpt) == summary['freeze_policy']['checkpoint_sha256'], 'R34 checkpoint changed: ' + str(ckpt))
        native.require(cfg['seed'] not in found, f"Two finished ResNet34 runs for seed {cfg['seed']}; keep one")
        found[cfg['seed']] = {'checkpoint': ckpt, 'epoch': summary['best_epoch'],
                              'val_f1': summary['validation_plain']['macro_f1_constrained'], 'sha256': native.sha256(ckpt)}
    native.require(set(found) == set(SEEDS), 'Finished ResNet34 runs not found for all seeds: ' + str(sorted(found)))
    return found


def load_r34(e52, torch, device, info):
    import torchvision
    from torch import nn
    m55 = module_at('stage55_for56', R34_FOLDER / '55_train_resnet34_srm.py')
    cls = m55.make_resnet34_class(torch, nn, torchvision)
    runners = {}
    for seed in SEEDS:
        saved = torch.load(info[seed]['checkpoint'], map_location='cpu', weights_only=True)
        e52.native.require(saved.get('epoch') == info[seed]['epoch'] and saved.get('arm') == 'rgb_srm', 'Wrong R34 checkpoint content')
        model = cls(pretrained_encoder=False); model.load_state_dict(saved['model_state_dict'], strict=True); del saved
        model = model.to(device).eval()

        def run(x, valid, model=model):
            with torch.inference_mode():
                out = model(torch.from_numpy(x).to(device), torch.from_numpy(valid).to(device))
                return out['mask_logits'][:, 0].float().cpu().numpy(), out['detection_logits'].float().cpu().numpy()
        runners[('r34', seed)] = run
        print(f'Loaded ResNet34 seed {seed} | epoch {info[seed]["epoch"]}', flush=True)
    return runners


def pick_low_miss(arrays, best_f1, best_t, common):
    for k in range(1, round(best_t * 1000) + 1):
        m = common.threshold_metrics(arrays, k / 1000)
        if m['au_pixel_fp_rate'] <= 0.01 and m['macro_f1'] >= best_f1 - LOW_MISS_TOLERANCE: return k / 1000, m
    return best_t, common.threshold_metrics(arrays, best_t)


def block_eval(blocks, labels, threshold):
    s, g, im = blocks['max'], blocks['gt'], blocks['image']
    n = len(labels); L = labels == 1; A = ~L; G = g > 0; P = s >= threshold; nb = np.bincount(im, minlength=n)
    tp = np.bincount(im, weights=P & G, minlength=n); fp = np.bincount(im, weights=P & ~G, minlength=n)
    fn = np.bincount(im, weights=~P & G, minlength=n); valid = L & (tp + fn > 0)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return {'threshold': float(threshold), 'macro_block_F1': float(f1[valid].mean()),
            'zero_overlap': int((valid & (tp == 0)).sum()), 'F1_ge_0.9': int((valid & (f1 >= .9)).sum()),
            'Au_block_FP': float(fp[A].sum() / nb[A].sum()), 'Au_images_with_alarm': int((A & (fp > 0)).sum())}


def run(folder, e52, e53):
    import cv2
    import torch
    native, evaluation, common, inputs = e52.native, e52.evaluation, e52.common, e52.inputs
    frozen = None
    if MODE == 'TEST':
        choices = sorted((HERE / 'reports').glob('ens56_VALIDATION_*/frozen_choice56.json'), reverse=True)
        native.require(bool(choices), "Run MODE='VALIDATION' first. No Test pixels were read")
        for f in (HERE / 'reports').glob('ens56_TEST_*/summary.json'):
            if common.read_json(f).get('status') == 'ENS56_TEST_PASSED': raise RuntimeError('Stage56 Test already done: ' + str(f.parent))
        frozen = common.read_json(choices[0])
        configs = {frozen['config']: [(tuple(m), f) for m, f in frozen['members']]}
    else:
        configs = {**CONFIGS, **CHECKS}

    policy = common.read_json(e52.CODE51 / 'reference' / 'approved_frozen_policy50.json')
    records = {r['entry_id']: r for r in policy['all12_policies']}
    entries = {x['id']: x for x in common.read_json(e52.CODE51 / 'reference' / 'checkpoints49.json')}
    engine, r18 = e52.load_models(entries, records, e52.PROJECT_ROOT, torch, cv2)
    runners = {('r18', s): r for s, r in r18.items()}
    info34 = r34_checkpoints(native, common.read_json)
    device = torch.device('cuda:0')
    runners.update(load_r34(e52, torch, device, info34))

    split = 'test' if MODE == 'TEST' else 'validation'
    rows = evaluation.evaluation_inventory(
        native.read_csv(engine.ORIGINAL_DATASET / 'split_manifest.csv'),
        native.read_csv(engine.ORIGINAL_DATASET / 'materialized_manifest_original.csv'),
        native.read_csv(engine.GEOMETRY_CSV), native.read_csv(engine.ORIGINAL_DATASET / 'reports/file_checksums.csv'),
        native.read_csv(engine.PROCESSED_DATASET / 'materialized_manifest_512.csv'), split)
    if MODE == 'SMOKE': rows = common.select_smoke(rows)
    needed = sorted({m for members in configs.values() for m in members})
    print(MODE, '|', split, 'images =', len(rows), '| passes per image =', len(needed), flush=True)

    audit_dir = folder / 'read_audit'; audit_dir.mkdir()
    audit = evaluation.SplitReadAudit(rows, engine.ORIGINAL_DATASET, engine.PROCESSED_DATASET, audit_dir, split)
    threshold = frozen['threshold_primary'] if frozen else None
    states = {n: e52.new_state() for n in configs}
    blocks = {n: {'max': [], 'gt': [], 'image': []} for n in configs if not n.startswith('single_')}
    try:
        dataset = evaluation.EvaluationDataset(rows, audit, engine.ORIGINAL_DATASET, engine.PROCESSED_DATASET, None, cv2)
        started = time.perf_counter()
        with engine.gpu_lock(e52.PROJECT_ROOT):
            for i in range(len(rows)):
                row, rgb, gt = dataset[i]
                passes = e52.predict_image(runners, rgb, needed)
                for name, members in configs.items():
                    logits, score = e52.combine(passes, members)
                    e52.collect(states[name], row, logits, score, gt, threshold)
                    if name in blocks:
                        _, mx, g, _, _ = e53.block_stats(inputs.stable_sigmoid(logits), (gt > 0).astype(np.float32), BLOCK)
                        blocks[name]['max'].append(mx.astype(np.float16)); blocks[name]['gt'].append(g.astype(np.float16))
                        blocks[name]['image'].append(np.full(len(mx), i, np.int32))
                del passes
                if i == 0 or (i + 1) % 50 == 0 or i + 1 == len(rows):
                    done = (time.perf_counter() - started) / 60
                    print(f'{i+1}/{len(rows)} | {done:.1f} min | about {done/(i+1)*(len(rows)-i-1):.0f} min left', flush=True)
                if (i + 1) % 200 == 0: gc.collect(); torch.cuda.empty_cache()
        native.require(not audit.blocked, 'Unexpected pixel read attempt')
        audit_summary = audit.summary()
    finally:
        audit.close()

    arrays = {n: e52.arrays_of(s) for n, s in states.items()}
    blk = {n: {k: np.concatenate(v[k]) for k in v} for n, v in blocks.items()}
    for n in blk:
        common.write_npz(folder / f'{n}_histograms.npz', arrays[n])
        np.savez_compressed(folder / f'{n}_blocks32.npz', **blk[n])
    labels = next(iter(arrays.values()))['labels']

    if MODE == 'SMOKE':
        out = {n: common.threshold_metrics(a, 0.2)['macro_f1'] for n, a in arrays.items()}
        common.write_json(folder / 'summary.json', {'status': 'ENS56_SMOKE_PASSED', 'images': len(rows),
                          'smoke_F1_at_0.2': out, 'read_audit': audit_summary})
        print('STATUS = ENS56_SMOKE_PASSED | now set MODE = VALIDATION', flush=True); return

    if MODE == 'VALIDATION':
        results = {n: common.summarise(a, float(a['exact_pixel_AP'][a['labels'] == 1].mean())) for n, a in arrays.items()}
        checks = {n: abs(results[n]['macro_f1_constrained'] - v) for n, v in EXPECTED.items()}
        bad = {n: d for n, d in checks.items() if d > 5e-4}
        native.require(not bad, 'Reproduction check failed: ' + json.dumps(bad))
        table = []
        for n in CONFIGS:
            r = results[n]
            table.append({'config': n, 'passes': len(CONFIGS[n]), 'threshold': r['threshold_constrained'],
                          'macro_f1': r['macro_f1_constrained'], 'macro_ap': r['macro_ap'], 'detection_auc': r['detection_auc'],
                          'Au_pixel_FP': r['au_pixel_fp_rate'], 'zero_overlap': r['zero_overlap']})
        best = max(table, key=lambda t: t['macro_f1'])
        low_t, low_m = pick_low_miss(arrays[best['config']], best['macro_f1'], best['threshold'], common)
        bsweep = [block_eval(blk[best['config']], labels, k / 1000) for k in range(5, 1000, 5)]
        bbest = max((b for b in bsweep if b['Au_block_FP'] <= 0.01), key=lambda b: b['macro_block_F1'])
        base = e52.per_image_f1(arrays['A_R18x3_flip4'], results['A_R18x3_flip4']['threshold_constrained'])
        paired = {n: e52.paired_bootstrap(base, e52.per_image_f1(arrays[n], results[n]['threshold_constrained']), BOOTSTRAP)
                  for n in CONFIGS if n != 'A_R18x3_flip4'}
        choice = {'config': best['config'], 'members': CONFIGS[best['config']], 'threshold_primary': best['threshold'],
                  'threshold_low_miss': low_t, 'block32_threshold': bbest['threshold'],
                  'Validation': {'primary': best, 'low_miss': low_m, 'block32': bbest},
                  'r34_checkpoints': {str(s): {'path': str(v['checkpoint']), 'sha256': v['sha256'], 'epoch': v['epoch']}
                                      for s, v in info34.items()},
                  'selected_on': 'Validation only; rules predeclared in the file header', 'post_hoc': True}
        common.write_json(folder / 'frozen_choice56.json', choice)
        common.write_json(folder / 'summary.json', {'status': 'ENS56_VALIDATION_PASSED', 'comparison': table,
                          'paired_vs_A': paired, 'reproduction_abs_diff': checks, 'frozen_choice': choice,
                          'singles': {n: results[n]['macro_f1_constrained'] for n in CHECKS},
                          'read_audit': audit_summary, 'Test_pixels_read': 0})
        print('\nconfig            passes thr    F1      AP      AUC     AuFP    zero')
        for t in table:
            print(f"{t['config']:17s} {t['passes']:3d}  {t['threshold']:.3f}  {t['macro_f1']:.4f}  {t['macro_ap']:.4f}  "
                  f"{t['detection_auc']:.4f}  {t['Au_pixel_FP']*100:.2f}%  {t['zero_overlap']}")
        for n, p in paired.items():
            print(f"{n} minus A: {p['mean_difference']:+.4f} (95% CI {p['CI95_low']:+.4f} to {p['CI95_high']:+.4f})")
        print(f"\nCHOSEN = {best['config']} | primary {best['threshold']} | low-miss {low_t} "
              f"(F1 {low_m['macro_f1']:.4f}, zero {low_m['zero_overlap']}) | block32 {bbest['threshold']} (F1 {bbest['macro_block_F1']:.4f})")
        print('STATUS = ENS56_VALIDATION_PASSED | send summary.json', flush=True); return

    name = frozen['config']; a = arrays[name]
    native.require(len(rows) == 2413, 'Wrong Test inventory')
    primary = evaluation.fixed_summary(a, frozen['threshold_primary'], rows)
    low = common.threshold_metrics(a, frozen['threshold_low_miss'])
    det = a['detection_probability'] >= .5; lab = a['labels'] == 1
    block = block_eval(blk[name], labels, frozen['block32_threshold'])
    common.write_csv(folder / 'per_image_metrics.csv', evaluation.per_image_rows(a, rows))
    common.write_json(folder / 'summary.json', {'status': 'ENS56_TEST_PASSED', 'post_hoc': True, 'config': name,
                      'pixel_primary': primary, 'pixel_low_miss': low, 'block32': block,
                      'detection_accuracy': float(((det & lab) | (~det & ~lab)).mean()),
                      'reference_stage52_D_Test': {'macro_f1_t0.100': 0.7863, 'macro_f1_t0.200': 0.7829, 'zero_t0.100': 42,
                                                   'block32_F1': 0.8356, 'detection_accuracy': 0.970},
                      'read_audit': audit_summary, 'thresholds_tuned_on_Test': False})
    print(f"TEST {name} | primary t={frozen['threshold_primary']} F1={primary['macro_f1']:.4f} zero={primary['zero_overlap']} | "
          f"low-miss t={frozen['threshold_low_miss']} F1={low['macro_f1']:.4f} zero={low['zero_overlap']} | "
          f"block32 F1={block['macro_block_F1']:.4f} | AUC={primary['detection']['AUC']:.4f}", flush=True)
    print('STATUS = ENS56_TEST_PASSED | send summary.json', flush=True)


def main():
    folder = HERE / 'reports' / datetime.now().strftime(f'ens56_{MODE}_%Y%m%d_%H%M%S'); folder.mkdir(parents=True)
    print('STAGE56 |', MODE, '| ResNet18 / ResNet34 / all-six ensembles | no training | reports =', folder, flush=True)
    e52 = module_at('ens52_for56', HERE / '52_ensemble_tta.py')
    e53 = module_at('blocks53_for56', HERE / '53_block_maps.py')
    try:
        run(folder, e52, e53)
    except BaseException as error:
        (folder / 'failure.json').write_text(json.dumps({'status': 'ENS56_FAILED', 'error': str(error),
                                              'traceback': traceback.format_exc()}, indent=2), encoding='utf-8')
        print('STATUS = ENS56_FAILED | see failure.json in', folder, flush=True)
        raise


if __name__ == '__main__':
    main()
