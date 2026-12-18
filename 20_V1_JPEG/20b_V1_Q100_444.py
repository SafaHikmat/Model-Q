"""Stage20b - DIAGNOSTIC: does the drop at JPEG 100 on CASIA v1 come from chroma subsampling (4:2:0)?
Run in Python IDLE with F5. Test only: no training, no threshold is chosen here, no weights change.
This is a diagnostic. It does not replace any number of stage20, and it is not used in the comparison table.

Why: in stage20 the final model fell from pooled F1 0.746 (original) to 0.650 at JPEG 100. The re-compression there
uses OpenCV defaults, which store colour at 4:2:0. The final model was trained on images re-saved at 4:4:4.
On CASIA v2 Test, 4:2:0 alone lowered the result at quality 95 from 0.711 (4:4:4) to 0.624 (4:2:0).

Fixed BEFORE running (predeclared):
  model, thresholds, images  exactly as stage20 (loaded with the stage20 / stage15 code)
  conditions
    Q100_420  OpenCV JPEG 100, 4:2:0 written explicitly. CHECK: must reproduce stage20 Q100
              (pooled 0.6496 / macro 0.4126, tolerance 0.002); otherwise the program stops.
    Q100_444  OpenCV JPEG 100, 4:4:4. The only change from Q100_420 is the chroma subsampling.
  reading     if Q100_444 is close to the original (0.746), the drop at JPEG 100 comes mainly from 4:2:0.
              If it stays close to 0.650, it does not. The result is reported whatever it is.
Order: MODE = 'SMOKE' (~3 min) -> MODE = 'FULL' (~35 min).
Put this file in   C:\\Users\\ASUS\\OneDrive\\Pictures\\IMD2020بري فاينل\\20_V1_JPEG\\20b_V1_Q100_444.py
Output (inside this folder): reports\\test20b_FULL\\summary.json and reports\\test20b_FULL_run_log.txt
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

# ======================= SETTINGS
MODE = 'FULL'       # 'SMOKE' -> 'FULL'
# =======================

CONDITIONS = ('Q100_420', 'Q100_444')
TOL = 0.002


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    return m


S20 = module_at('stage20_for20b', HERE / '20_V1_JPEG_FINAL.py')   # its main() is not run
S15, S67, E, T03 = S20.S15, S20.S67, S20.E, S20.T03
require, read_json = E.require, S20.read_json
REF20 = HERE / 'reports' / 'test20_FULL'
OUT = HERE / 'reports' / 'test20b_FULL'


def recompress(rgb, quality, sampling, cv2):
    require(hasattr(cv2, 'IMWRITE_JPEG_SAMPLING_FACTOR'),
            'This OpenCV has no IMWRITE_JPEG_SAMPLING_FACTOR (needs OpenCV 4.5.5 or newer)')
    factor = {'420': cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420, '444': cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444}[sampling]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality),
                                         int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR), int(factor)])
    require(ok, 'JPEG encoding failed')
    out = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    require(out.shape == rgb.shape, 'Re-compression changed the image size')
    return out


def part_done(c):
    f = OUT / c / 'summary.json'
    return f.is_file() and read_json(f).get('status') == 'PART_PASSED'


def run(log):
    T03.verify_recipe()
    ref_file = REF20 / 'Q100' / 'summary.json'
    require(ref_file.is_file() and read_json(ref_file).get('status') == 'PART_PASSED', 'stage20 Q100 result not found')
    ref = read_json(ref_file)['results']
    orig = read_json(REF20 / 'original' / 'summary.json')['results']
    log(f"stage20 reference: original pooled {orig['pooled_f1_0.5']:.4f} | Q100 pooled {ref['pooled_f1_0.5']:.4f}, "
        f"macro {ref['macro_f1_primary']:.4f}")
    path, choice = S15.frozen('new')
    log('Frozen choice:', path.parent.name, '|', choice['config'], '| nothing is chosen here')
    todo = [c for c in CONDITIONS if MODE == 'SMOKE' or not part_done(c)]
    for c in CONDITIONS:
        if c not in todo:
            log(f'Condition {c}: already passed - skipped (one run only)')
    root = OUT if MODE == 'FULL' else HERE / 'reports' / datetime.now().strftime('test20b_SMOKE_%Y%m%d_%H%M%S')
    if todo:
        import cv2, torch, torchvision
        from torch import nn
        log('OpenCV', cv2.__version__)
        srm, recipe, tools = T03.load_casia_modules()
        device = E.setup_cuda(torch, 2026)
        models = S15.load_models('new', choice, torch, torchvision, nn, srm, log, device)
        s60 = module_at('stage60_for20b', S15.STAGE60)
        e52 = module_at('ens52_for20b', s60.CODE_DIR / '52_ensemble_tta.py')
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
                image = recompress(rgb, 100, c.split('_')[1], cv2)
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
            check = None
            if c == 'Q100_420' and MODE == 'FULL':
                check = {'stage20_pooled': ref['pooled_f1_0.5'], 'this_pooled': r['pooled_f1_0.5'],
                         'stage20_macro': ref['macro_f1_primary'], 'this_macro': r['macro_f1_primary']}
                log(f"CHECK vs stage20 Q100: pooled {r['pooled_f1_0.5']:.4f} vs {ref['pooled_f1_0.5']:.4f} | "
                    f"macro {r['macro_f1_primary']:.4f} vs {ref['macro_f1_primary']:.4f}")
                require(abs(r['pooled_f1_0.5'] - ref['pooled_f1_0.5']) <= TOL and
                        abs(r['macro_f1_primary'] - ref['macro_f1_primary']) <= TOL,
                        'CHECK FAILED: explicit 4:2:0 does not reproduce stage20 Q100. Stop and send the run log.')
            summary = {'status': 'PART_PASSED' if MODE == 'FULL' else 'PART_SMOKE_PASSED', 'condition': c,
                       'mode': MODE, 'diagnostic_only': True, 'results': r, 'check_vs_stage20': check,
                       'minutes': (time.perf_counter() - t0) / 60, 'opencv': cv2.__version__,
                       'program_sha256': E.sha256(Path(__file__)), 'thresholds_chosen_here': False,
                       'weights_updated': False}
            E.atomic_json(folder / 'summary.json', summary)
            log(f"{c}: pooled@.5 {r['pooled_f1_0.5']:.4f} | macro F1 {r['macro_f1_primary']:.4f} | "
                f"macro@.5 {r['macro_f1_0.5']:.4f} | AUC {r['detection_AUC']:.4f} | zero {r['zero_overlap']}/{r['tampered_images']}")
            for k, v in r.get('per_type', {}).items():
                log(f"   {k}: macro F1 {v['macro_f1_primary']:.4f} | pooled@.5 {v['pooled_f1_0.5']:.4f} | n {v['images']}")
            log(f'CONDITION {c} {summary["status"]} | {summary["minutes"]:.0f} min')
            del col, a, b; gc.collect()
    if MODE == 'SMOKE':
        log("STATUS = TEST20b_SMOKE_PASSED | now set MODE = 'FULL' (about 35 min)"); return
    if all(part_done(c) for c in CONDITIONS):
        res = {c: read_json(OUT / c / 'summary.json')['results'] for c in CONDITIONS}
        log('\nCASIA v1, final model, pooled F1 at 0.5 (macro F1 at frozen threshold)')
        log(f"  original (stage20)   {orig['pooled_f1_0.5']:.3f} ({orig['macro_f1_primary']:.3f})")
        for c in CONDITIONS:
            log(f"  JPEG 100, {c[-3]}:{c[-2]}:{c[-1]}     {res[c]['pooled_f1_0.5']:.3f} ({res[c]['macro_f1_primary']:.3f})")
        E.atomic_json(OUT / 'summary.json', {'status': 'TEST20b_FULL_PASSED', 'diagnostic_only': True,
                                             'original_stage20': {k: orig[k] for k in ('pooled_f1_0.5', 'macro_f1_primary')},
                                             'results': {c: {k: res[c][k] for k in ('pooled_f1_0.5', 'macro_f1_primary',
                                                                                    'detection_AUC', 'zero_overlap')}
                                                         for c in CONDITIONS},
                                             'per_type': {c: res[c].get('per_type') for c in CONDITIONS}})
        log('STATUS = TEST20b_FULL_PASSED | send reports\\test20b_FULL_run_log.txt')


def main():
    require(MODE in ('SMOKE', 'FULL'), "MODE must be 'SMOKE' or 'FULL'")
    (HERE / 'reports').mkdir(exist_ok=True)
    log = E.Logger(HERE / 'reports' / f'test20b_{MODE}_run_log.txt')
    log('STAGE20b DIAGNOSTIC: JPEG 100 with 4:2:0 vs 4:4:4 (CASIA v1, final model) |', MODE, '|',
        datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    try:
        run(log)
    except BaseException as error:
        E.atomic_json(HERE / 'reports' / f'test20b_{MODE}_failure.json', {'error': str(error), 'traceback': traceback.format_exc()})
        log('STATUS = TEST20b_FAILED |', error)
        raise


if __name__ == '__main__':
    main()
