"""Stage20 - CASIA v1 under JPEG re-compression for the FINAL model (3 x ResNet34, Q95 data), Mesorch quality levels.
Run in Python IDLE with F5. Test only: no training, no threshold is chosen here, no weights change.

Why: stage69 ran this test for the PREVIOUS model (6 models, 05_JOINT_JPEG). Chapter 4 reports the FINAL model, so the
same test is repeated on it, with the quality levels of Mesorch (AAAI 2025, Table 2): JPEG 100, 90, 80, 70, 60, 50.
It also checks one point: the previous model lost 0.050 pooled F1 from the original files to JPEG 100
(Mesorch lost 0.009). A smaller drop for the final model would show less dependence on compression traces.

Fixed BEFORE running (predeclared):
  model       stage12 B_R34x3_flip4 (q95_r34_seed2026/2027/2028_FULL100, 4 flips = 12 passes), SHA256 checked,
              loaded with the stage15 code (same as the one-time Test)
  thresholds  the frozen CASIA thresholds of stage12 - nothing is chosen here
  images      CASIA v1 (920 Tp + 800 Au), the stage60 inventory, as stage15 part new_v1
  conditions  original (reproduction check: must match stage15 new_v1, macro 0.582 / pooled 0.746, tolerance 0.002)
              and JPEG 100, 90, 80, 70, 60, 50, re-compressed in memory with the stage63 function (OpenCV, whole
              image, mask unchanged), the same as stage69
  reported    for EVERY condition, whatever the result: pooled F1 at 0.5 (to compare with Mesorch), macro F1 at the
              frozen threshold and at 0.5, pixel AP, detection AUC, zero-overlap images, Au pixel FP, per tamper type
Each condition is one part; a part that already passed is skipped, so after a crash press F5 again.
Order: MODE = 'SMOKE' (~10 min, a few images, writes nothing that counts) -> MODE = 'FULL' (about 2-3 h).
Put this file in   C:\\Users\\ASUS\\OneDrive\\Pictures\\IMD2020بري فاينل\\20_V1_JPEG\\20_V1_JPEG_FINAL.py
Output (inside this folder): reports\\test20_FULL\\summary.json and reports\\test20_FULL_run_log.txt
Run it ONLY when nothing else uses the GPU.
"""
from collections import Counter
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
MODE = 'FULL'       # 'SMOKE' -> 'FULL'
# =======================

CONDITIONS = ('original', 'Q100', 'Q90', 'Q80', 'Q70', 'Q60', 'Q50')
REPRO_TOL = 0.002
MESORCH = {   # Mesorch, AAAI 2025, Table 2, CASIA v1, F1 at 0.5 (for the side-by-side table only)
    'Mesorch': {'original': 0.8398, 'Q100': 0.8312, 'Q90': 0.8194, 'Q80': 0.7716, 'Q70': 0.7706, 'Q60': 0.7285, 'Q50': 0.6552},
    'TruFor':  {'original': 0.8208, 'Q100': 0.8060, 'Q90': 0.7938, 'Q80': 0.7017, 'Q70': 0.6852, 'Q60': 0.6329, 'Q50': 0.4942},
    'CAT-Net': {'original': 0.8081, 'Q100': 0.7896, 'Q90': 0.7858, 'Q80': 0.7431, 'Q70': 0.7230, 'Q60': 0.6838, 'Q50': 0.6132},
    'PSCC-Net': {'original': 0.6304, 'Q100': 0.6220, 'Q90': 0.5789, 'Q80': 0.4930, 'Q70': 0.4518, 'Q60': 0.3846, 'Q50': 0.2869},
    'MVSS-Net': {'original': 0.5832, 'Q100': 0.5695, 'Q90': 0.5446, 'Q80': 0.5170, 'Q70': 0.4906, 'Q60': 0.4489, 'Q50': 0.3888}}


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    return m


S15 = module_at('stage15_for20', BASE / '15_Q95_TEST' / '15_TEST_Q95.py')   # its main() is not run
S67, E, T03 = S15.S67, S15.E, S15.T03
require, read_json = E.require, S15.read_json
REF15 = BASE / '15_Q95_TEST' / 'reports' / 'test15_FULL' / 'new_v1' / 'summary.json'
OLD69 = BASE / '08_JPEG_FINAL' / 'reports' / 'test69_v1_jpeg_FULL'   # previous model, for the table only
OUT = HERE / 'reports' / 'test20_FULL'


def part_done(c):
    f = OUT / c / 'summary.json'
    return f.is_file() and read_json(f).get('status') == 'PART_PASSED'


def stage15_v1():
    require(REF15.is_file() and read_json(REF15).get('status') == 'PART_PASSED', 'stage15 part new_v1 not found')
    return read_json(REF15)['results']


def run(log):
    T03.verify_recipe()
    path, choice = S15.frozen('new')
    log('Frozen choice:', path.parent.name, '|', choice['config'], '| nothing is chosen here')
    ref = stage15_v1()
    log(f"stage15 new_v1 reference: macro {ref['macro_f1_primary']:.4f} | pooled@.5 {ref['pooled_f1_0.5']:.4f}")
    todo = [c for c in CONDITIONS if MODE == 'SMOKE' or not part_done(c)]
    for c in CONDITIONS:
        if c not in todo:
            log(f'Condition {c}: already passed - skipped (one run only)')
    if not todo:
        log('All conditions already done.'); return finish(ref, log)
    root = OUT if MODE == 'FULL' else HERE / 'reports' / datetime.now().strftime('test20_SMOKE_%Y%m%d_%H%M%S')

    import cv2, torch, torchvision
    from torch import nn
    srm, recipe, tools = T03.load_casia_modules()
    device = E.setup_cuda(torch, 2026)
    models = S15.load_models('new', choice, torch, torchvision, nn, srm, log, device)
    s60 = module_at('stage60_for20', S15.STAGE60)
    s63 = module_at('stage63_for20', S67.STAGE63)
    e52 = module_at('ens52_for20', s60.CODE_DIR / '52_ensemble_tta.py')
    thr = choice['frozen_per_dataset']['CASIA']

    rows, excluded = s60.build_inventory(e52.native)
    if MODE == 'SMOKE':
        rows = s60.select_smoke(rows)
    log(f'CASIA v1 images: {len(rows)} {dict(Counter(r["tamper_type"] for r in rows))} | excluded {len(excluded)}')

    for c in todo:
        folder = root / c; folder.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter(); log('=' * 60, f'\nCONDITION {c} | {MODE}')
        col = S67.Collector(tools); notes = []
        for i, row in enumerate(rows):
            rgb, gt = s60.read_pair(row, cv2, e52.native, notes)
            image = rgb if c == 'original' else s63.recompress(rgb, int(c[1:]), cv2)
            require(image.shape == rgb.shape, 'Re-compression changed the image size')
            lg, dt = S15.ensemble(models, image, device, torch)
            col.add(row['filename'], row['filename'], row['tamper_type'] if row['class'] == 'Tp' else '',
                    int(row['class'] == 'Tp'), lg, dt, gt > 0)
            if i == 0 or (i + 1) % 100 == 0 or i + 1 == len(rows):
                el = (time.perf_counter() - t0) / 60
                log(f'  {c} {i + 1}/{len(rows)} | {el:.1f} min | about {el / (i + 1) * (len(rows) - i - 1):.0f} min left')
            if (i + 1) % 100 == 0:
                gc.collect(); torch.cuda.empty_cache()
        a, b = col.arrays(); np.savez_compressed(folder / 'histograms.npz', **a)
        r = S67.evaluate(a, b, thr, clustered=False)
        repro = None
        if c == 'original' and MODE == 'FULL':   # reproduction check against stage15 new_v1
            repro = {'stage15_macro': ref['macro_f1_primary'], 'this_macro': r['macro_f1_primary'],
                     'stage15_pooled': ref['pooled_f1_0.5'], 'this_pooled': r['pooled_f1_0.5']}
            log(f"REPRODUCTION CHECK: macro {r['macro_f1_primary']:.4f} vs {ref['macro_f1_primary']:.4f} | "
                f"pooled {r['pooled_f1_0.5']:.4f} vs {ref['pooled_f1_0.5']:.4f}")
            require(abs(r['macro_f1_primary'] - ref['macro_f1_primary']) <= REPRO_TOL and
                    abs(r['pooled_f1_0.5'] - ref['pooled_f1_0.5']) <= REPRO_TOL,
                    'Reproduction check FAILED: original differs from stage15. Stop and send the run log.')
        summary = {'status': 'PART_PASSED' if MODE == 'FULL' else 'PART_SMOKE_PASSED', 'condition': c, 'mode': MODE,
                   'model': choice['config'], 'results': r, 'reproduction_check': repro,
                   'minutes': (time.perf_counter() - t0) / 60, 'frozen_choice': str(path),
                   'program_sha256': E.sha256(Path(__file__)), 'thresholds_chosen_here': False,
                   'weights_updated': False, 'excluded': excluded, 'non_binary_masks': notes}
        E.atomic_json(folder / 'summary.json', summary)
        log(f"{c}: pooled@.5 {r['pooled_f1_0.5']:.4f} | macro F1 {r['macro_f1_primary']:.4f} | macro@.5 {r['macro_f1_0.5']:.4f} "
            f"| AP {r['macro_AP']:.4f} | AUC {r['detection_AUC']:.4f} | zero {r['zero_overlap']}/{r['tampered_images']} "
            f"| Au FP {100 * r['Au_pixel_FP']:.2f}%")
        for k, v in r.get('per_type', {}).items():
            log(f"   {k}: macro F1 {v['macro_f1_primary']:.4f} | pooled@.5 {v['pooled_f1_0.5']:.4f} | n {v['images']}")
        log(f'CONDITION {c} {summary["status"]} | {summary["minutes"]:.0f} min')
        del col, a, b; gc.collect()
    if MODE == 'FULL':
        finish(ref, log)
    else:
        log("STATUS = TEST20_SMOKE_PASSED | now set MODE = 'FULL' (about 2-3 h)")


def finish(ref, log):
    if not all(part_done(c) for c in CONDITIONS):
        log('Some conditions are not finished yet - press F5 again to continue.'); return
    res = {c: read_json(OUT / c / 'summary.json')['results'] for c in CONDITIONS}
    ours = {c: {k: res[c][k] for k in ('pooled_f1_0.5', 'macro_f1_primary', 'macro_f1_0.5', 'detection_AUC',
                                       'zero_overlap', 'Au_pixel_FP')} for c in CONDITIONS}
    old = {}
    for c in CONDITIONS:   # previous model (stage69), only if its results are there
        f = OLD69 / c / 'summary.json'
        if f.is_file() and read_json(f).get('status') == 'PART_PASSED':
            old[c] = read_json(f)['results']['pooled_f1_0.5']
    E.atomic_json(OUT / 'summary.json', {'status': 'TEST20_FULL_PASSED', 'test_set': 'CASIA v1 (920 Tp + 800 Au)',
                                         'final_model': ours, 'previous_model_stage69_pooled': old,
                                         'mesorch_table2_F1_at_0.5': MESORCH,
                                         'stage15_reference': {k: ref[k] for k in ('macro_f1_primary', 'pooled_f1_0.5')},
                                         'per_type': {c: res[c].get('per_type') for c in CONDITIONS}})
    log('\nCASIA v1 under JPEG - F1 at 0.5 (ours: pooled) | ' + ' | '.join(CONDITIONS))
    log(f"  {'Final (pooled)':15s}" + ''.join(f"{ours[c]['pooled_f1_0.5']:8.3f}" for c in CONDITIONS))
    log(f"  {'Final (macro)':15s}" + ''.join(f"{ours[c]['macro_f1_0.5']:8.3f}" for c in CONDITIONS))
    if len(old) == len(CONDITIONS):
        log(f"  {'Previous':15s}" + ''.join(f'{old[c]:8.3f}' for c in CONDITIONS))
    for m, v in MESORCH.items():
        log(f'  {m:15s}' + ''.join(f'{v[c]:8.3f}' for c in CONDITIONS))
    d = ours['original']['pooled_f1_0.5'] - ours['Q100']['pooled_f1_0.5']
    log(f'  Drop original -> JPEG 100 (final model): {d:.3f}')
    log('STATUS = TEST20_FULL_PASSED | send reports\\test20_FULL_run_log.txt')


def main():
    require(MODE in ('SMOKE', 'FULL'), "MODE must be 'SMOKE' or 'FULL'")
    (HERE / 'reports').mkdir(exist_ok=True)
    log = E.Logger(HERE / 'reports' / f'test20_{MODE}_run_log.txt')
    log('STAGE20 CASIA v1 under JPEG, FINAL model (test only) |', MODE, '|', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    try:
        run(log)
    except BaseException as error:
        E.atomic_json(HERE / 'reports' / f'test20_{MODE}_failure.json', {'error': str(error), 'traceback': traceback.format_exc()})
        log('STATUS = TEST20_FAILED |', error)
        raise


if __name__ == '__main__':
    main()
