"""Stage17 - JPEG robustness of the FINAL model (B_R34x3_flip4) on the CASIA v2 Test split.
Same test as the old model's part 'v2_test_jpeg' in stage67, so the two can be compared directly:
  - the ORIGINAL CASIA v2 Test files are decoded, then re-compressed IN MEMORY at JPEG 95 / 85 / 75 / 65
    (the same s63.recompress function as stage67). Files on disk are never changed.
  - models and thresholds are the frozen ones of stage12 (CASIA thresholds). NOTHING is chosen here.
  - only the listed CASIA v2 Test files can be opened (read gate from stage15).
This is a robustness measurement, predeclared like stage67; it is not used to choose anything.

Run in Python IDLE with F5.  MODE = 'SMOKE' (~5 min, a few images)  ->  MODE = 'FULL' (~1.5-2 h).
Run it ONLY when nothing else uses the GPU. If FULL already passed, it only prints the table again.
Put this file in  C:\\Users\\ASUS\\OneDrive\\Pictures\\IMD2020بري فاينل\\17_Q95_JPEG\\17_JPEG_TEST_Q95.py
Output: 17_Q95_JPEG\\reports\\jpeg17_FULL\\summary.json  and  run_log_FULL.txt
"""
from datetime import datetime
from pathlib import Path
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

QUALITIES = (95, 85, 75, 65)


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    return m


S15 = module_at('stage15_for17', BASE / '15_Q95_TEST' / '15_TEST_Q95.py')   # its main() is not run
S67, E, T03, Q = S15.S67, S15.E, S15.T03, S15.Q
require, read_json = E.require, S15.read_json
OLD_JPEG = S15.TEST67 / 'v2_test_jpeg' / 'summary.json'
OUT = HERE / 'reports' / 'jpeg17_FULL'


def table(log):
    new = read_json(OUT / 'summary.json')['results']
    old = read_json(OLD_JPEG)['results'] if OLD_JPEG.is_file() else {}
    t15 = BASE / '15_Q95_TEST' / 'reports' / 'test15_FULL'
    base = {'new': read_json(t15 / 'new_orig_casia' / 'summary.json')['results'],
            'old': read_json(t15 / 'old_orig_casia' / 'summary.json')['results']}
    log('\nCASIA v2 Test, original files re-compressed in memory - macro pixel F1 at each model\'s frozen threshold')
    log(f'  {"condition":12s}{"old model":>12s}{"new model":>12s}   |  detection AUC old / new')
    rows = [('no recompr.', base['old'], base['new'])] + \
           [(f'JPEG {q}', old.get(f'Q{q}'), new[f'Q{q}']) for q in QUALITIES]
    for name, o, n in rows:
        of = f"{o['macro_f1_primary']:.4f}" if o else '   -'
        oa = f"{o['detection_AUC']:.4f}" if o else '  -'
        log(f'  {name:12s}{of:>12s}{n["macro_f1_primary"]:>12.4f}   |  {oa} / {n["detection_AUC"]:.4f}')
    log('  (no recompr. = stage15 parts old_orig_casia / new_orig_casia)')


def run(log):
    if MODE == 'FULL' and (OUT / 'summary.json').is_file() and \
            read_json(OUT / 'summary.json').get('status') == 'JPEG17_FULL_PASSED':
        log('FULL already passed (one run only) - table only.'); return table(log)
    T03.verify_recipe()
    new_path, choice = S15.frozen('new')
    log('Frozen choice:', new_path.parent.name, '|', choice['config'])
    thr = choice['frozen_per_dataset']['CASIA']
    s63 = module_at('stage63_for17', S67.STAGE63)

    import cv2, torch, torchvision
    from torch import nn
    srm, recipe, tools = T03.load_casia_modules()
    device = E.setup_cuda(torch, 2026)
    models = S15.load_models('new', choice, torch, torchvision, nn, srm, log, device)

    rows = S15.test_rows('CASIA', 'original')
    if MODE == 'SMOKE':
        rows = E.smoke_subset(rows, 3, 3)
    guard = S15.TestGuard(Q.DATA_ROOT, rows)
    cols = {q: S67.Collector(tools) for q in QUALITIES}
    folder = OUT if MODE == 'FULL' else HERE / 'reports' / datetime.now().strftime('jpeg17_SMOKE_%Y%m%d_%H%M%S')
    folder.mkdir(parents=True, exist_ok=True)
    log(f'CASIA v2 Test (original files): {len(rows)} images | qualities {QUALITIES} | {MODE}')
    t0 = time.perf_counter()
    for i, row in enumerate(rows):
        rgb, mask = E.load_pair(row, guard)
        truth = mask > 0
        for q in QUALITIES:
            image = s63.recompress(rgb, q, cv2)
            require(image.shape == rgb.shape, 'Re-compression changed the image size')
            lg, dt = S15.ensemble(models, image, device, torch)
            cols[q].add(row['name'], row['group'], row['kind'], row['label'], lg, dt, truth)
        if i == 0 or (i + 1) % 50 == 0 or i + 1 == len(rows):
            el = (time.perf_counter() - t0) / 60
            log(f'  {i + 1}/{len(rows)} | {el:.1f} min | about {el / (i + 1) * (len(rows) - i - 1):.0f} min left')
        if (i + 1) % 100 == 0:
            gc.collect(); torch.cuda.empty_cache()
    require(not guard.blocked, 'Unexpected read attempt')

    results = {}
    for q, col in cols.items():
        a, b = col.arrays(); np.savez_compressed(folder / f'Q{q}_histograms.npz', **a)
        results[f'Q{q}'] = S67.evaluate(a, b, thr, clustered=False)
        r = results[f'Q{q}']
        log(f"JPEG {q}: F1 {r['macro_f1_primary']:.4f} (CI {r['macro_f1_primary_CI95'][0]:.3f}-"
            f"{r['macro_f1_primary_CI95'][1]:.3f}) | F1@.5 {r['macro_f1_0.5']:.4f} | AP {r['macro_AP']:.4f} | "
            f"AUC {r['detection_AUC']:.4f} | zero {r['zero_overlap']}/{r['tampered_images']}")
    summary = {'status': 'JPEG17_FULL_PASSED' if MODE == 'FULL' else 'JPEG17_SMOKE_PASSED', 'mode': MODE,
               'model': choice['config'], 'frozen_choice': str(new_path), 'thresholds_CASIA': thr,
               'source_files': 'original CASIA v2 Test files, re-compressed in memory (stage63 recompress)',
               'results': results, 'minutes': (time.perf_counter() - t0) / 60,
               'read_guard': {'test_file_reads': guard.reads, 'blocked_attempts': len(guard.blocked)},
               'program_sha256': E.sha256(Path(__file__)), 'thresholds_chosen_here': False, 'weights_updated': False}
    E.atomic_json(folder / 'summary.json', summary)
    if MODE == 'FULL':
        table(log)
        log('STATUS = JPEG17_FULL_PASSED | send reports\\run_log_FULL.txt')
    else:
        log("STATUS = JPEG17_SMOKE_PASSED | now set MODE = 'FULL' (about 1.5-2 h)")


def main():
    require(MODE in ('SMOKE', 'FULL'), "MODE must be 'SMOKE' or 'FULL'")
    (HERE / 'reports').mkdir(exist_ok=True)
    log = E.Logger(HERE / 'reports' / f'run_log_{MODE}.txt')
    log('STAGE17 JPEG ROBUSTNESS (final model, CASIA v2 Test) |', MODE, '|', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    try:
        run(log)
    except BaseException as error:
        E.atomic_json(HERE / 'reports' / f'failure_{MODE}.json', {'status': 'JPEG17_FAILED', 'error': str(error),
                                                                  'traceback': traceback.format_exc()})
        log('STATUS = JPEG17_FAILED |', error)
        raise


if __name__ == '__main__':
    main()
