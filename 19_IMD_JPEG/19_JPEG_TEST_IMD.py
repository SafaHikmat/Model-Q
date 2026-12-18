"""Stage19 - JPEG robustness on the IMD2020 Test split, for the FINAL model and the PREVIOUS model.
The same test as stage17 (CASIA v2 Test), now on IMD2020, so Chapter 4 has the robustness result for both datasets:
  - the ORIGINAL IMD2020 Test files (82 Au + 398 Tp) are decoded, then re-compressed IN MEMORY at JPEG 95 / 85 / 75 / 65
    (the same s63.recompress function as stage17 and stage67). Files on disk are never changed.
  - models and thresholds are the frozen ones (stage12 for the final model, stage66 for the previous model),
    IMD2020 thresholds. NOTHING is chosen here. No weights change.
  - only the listed IMD2020 Test files can be opened (read gate from stage15).
  - condition 'none' (no re-compression) must reproduce the stage15 results (new_orig_imd / old_orig_imd).
    If it does not, the program stops: that would mean something changed.
Bootstrap CIs are clustered by original photo (as stage15 for IMD2020).
This is a robustness measurement only; it is not used to choose anything. The result is reported whatever it is.

Run in Python IDLE with F5.   MODE = 'SMOKE' (~10 min, a few images)  ->  MODE = 'FULL' (several hours, overnight).
Run it ONLY when nothing else uses the GPU. A model that already passed is skipped, so after a crash press F5 again.
Put this file in   C:\\Users\\ASUS\\OneDrive\\Pictures\\IMD2020بري فاينل\\19_IMD_JPEG\\19_JPEG_TEST_IMD.py
Output (inside this folder): reports\\jpeg19_FULL\\new\\summary.json, reports\\jpeg19_FULL\\old\\summary.json,
                             reports\\run_log_FULL.txt (send this file when it finishes)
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
MODE = 'FULL'            # 'SMOKE' first, then 'FULL'
MODELS = ('new', 'old')   # new = final model (3 x ResNet34), old = previous model (6 models). The final model runs first.
# =======================

CONDITIONS = ('none', 95, 85, 75, 65)     # 'none' = original file, no re-compression (reproduction check)
REPRO_TOL = 0.002                         # allowed difference from stage15 for 'none'


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    return m


S15 = module_at('stage15_for19', BASE / '15_Q95_TEST' / '15_TEST_Q95.py')   # its main() is not run
S67, E, T03, Q = S15.S67, S15.E, S15.T03, S15.Q
require, read_json = E.require, S15.read_json
T15 = BASE / '15_Q95_TEST' / 'reports' / 'test15_FULL'
OUT = HERE / 'reports' / 'jpeg19_FULL'


def cname(c):
    return 'none' if c == 'none' else f'Q{c}'


def done(kind):
    f = OUT / kind / 'summary.json'
    return f.is_file() and read_json(f).get('status') == 'JPEG19_MODEL_PASSED'


def table(log):
    log('\nIMD2020 Test (398 tampered), original files re-compressed in memory - macro pixel F1 at each model\'s frozen threshold')
    log(f'  {"condition":12s}{"previous":>10s}{"final":>10s}{"diff":>9s}   | AUC prev / final | zero overlap prev / final')
    res = {k: read_json(OUT / k / 'summary.json')['results'] for k in ('old', 'new') if done(k)}
    for c in CONDITIONS:
        o = res.get('old', {}).get(cname(c)); n = res.get('new', {}).get(cname(c))
        f = lambda r, k, w: f'{r[k]:.4f}' if r else '-'
        diff = f"{n['macro_f1_primary'] - o['macro_f1_primary']:+.4f}" if (o and n) else '-'
        name = 'no recompr.' if c == 'none' else f'JPEG {c}'
        log(f"  {name:12s}{f(o, 'macro_f1_primary', 0):>10s}{f(n, 'macro_f1_primary', 0):>10s}{diff:>9s}   | "
            f"{f(o, 'detection_AUC', 0)} / {f(n, 'detection_AUC', 0)} | "
            f"{(str(o['zero_overlap']) if o else '-')} / {(str(n['zero_overlap']) if n else '-')}")


def run(log):
    T03.verify_recipe()
    choices = {}
    for kind in MODELS:
        p, c = S15.frozen(kind); choices[kind] = (p, c)
        log(f'{kind} frozen choice: {p.parent.name} | {c["config"]} | IMD2020 thresholds {c["frozen_per_dataset"]["IMD2020"]}')
    todo = [k for k in MODELS if MODE == 'SMOKE' or not done(k)]
    for k in MODELS:
        if k not in todo:
            log(f'Model {k}: already passed - skipped (one run only)')
    if not todo:
        log('All models already done.'); return table(log)

    import cv2, torch, torchvision
    from torch import nn
    srm, recipe, tools = T03.load_casia_modules()
    device = E.setup_cuda(torch, 2026)
    s63 = module_at('stage63_for19', S67.STAGE63)
    rows = S15.test_rows('IMD2020', 'original')
    if MODE == 'SMOKE':
        rows = E.smoke_subset(rows, 3, 3)
    root = OUT if MODE == 'FULL' else HERE / 'reports' / datetime.now().strftime('jpeg19_SMOKE_%Y%m%d_%H%M%S')

    for kind in todo:
        path, choice = choices[kind]
        thr = choice['frozen_per_dataset']['IMD2020']
        gc.collect(); torch.cuda.empty_cache()
        models = S15.load_models(kind, choice, torch, torchvision, nn, srm, log, device)
        guard = S15.TestGuard(Q.DATA_ROOT, rows)
        cols = {c: S67.Collector(tools) for c in CONDITIONS}
        folder = root / kind; folder.mkdir(parents=True, exist_ok=True)
        log('=' * 60, f'\nMODEL {kind} | IMD2020 Test (original files): {len(rows)} images | conditions {CONDITIONS} | {MODE}')
        t0 = time.perf_counter()
        for i, row in enumerate(rows):
            rgb, mask = E.load_pair(row, guard)
            truth = mask > 0
            for c in CONDITIONS:
                image = rgb if c == 'none' else s63.recompress(rgb, c, cv2)
                require(image.shape == rgb.shape, 'Re-compression changed the image size')
                lg, dt = S15.ensemble(models, image, device, torch)
                cols[c].add(row['name'], row['group'], row['kind'], row['label'], lg, dt, truth)
            if i == 0 or (i + 1) % 25 == 0 or i + 1 == len(rows):
                el = (time.perf_counter() - t0) / 60
                log(f'  {kind} {i + 1}/{len(rows)} | {el:.1f} min | about {el / (i + 1) * (len(rows) - i - 1):.0f} min left')
            if (i + 1) % 50 == 0:
                gc.collect(); torch.cuda.empty_cache()
        require(not guard.blocked, 'Unexpected read attempt')

        results = {}
        for c, col in cols.items():
            a, b = col.arrays(); np.savez_compressed(folder / f'{cname(c)}_histograms.npz', **a)
            results[cname(c)] = S67.evaluate(a, b, thr, clustered=True)
            r = results[cname(c)]
            log(f"{kind} {cname(c)}: F1 {r['macro_f1_primary']:.4f} (CI {r['macro_f1_primary_CI95'][0]:.3f}-"
                f"{r['macro_f1_primary_CI95'][1]:.3f}) | F1@.5 {r['macro_f1_0.5']:.4f} | AP {r['macro_AP']:.4f} | "
                f"AUC {r['detection_AUC']:.4f} | zero {r['zero_overlap']}/{r['tampered_images']}")

        repro = None
        if MODE == 'FULL':
            ref_file = T15 / f'{kind}_orig_imd' / 'summary.json'
            require(ref_file.is_file(), 'stage15 result not found: ' + str(ref_file))
            ref = read_json(ref_file)['results']['macro_f1_primary']
            got = results['none']['macro_f1_primary']
            repro = {'stage15': ref, 'this_program': got, 'difference': got - ref}
            log(f'REPRODUCTION CHECK {kind}: stage15 {ref:.4f} | this program {got:.4f} | difference {got - ref:+.4f}')
            require(abs(got - ref) <= REPRO_TOL, 'Reproduction check FAILED: the no-recompression result differs from '
                                                 'stage15. Stop and send run_log_FULL.txt. Nothing is reported.')
        summary = {'status': 'JPEG19_MODEL_PASSED' if MODE == 'FULL' else 'JPEG19_SMOKE_PASSED', 'mode': MODE,
                   'model_kind': kind, 'model': choice['config'], 'frozen_choice': str(path), 'thresholds_IMD2020': thr,
                   'source_files': 'original IMD2020 Test files, re-compressed in memory (stage63 recompress, OpenCV)',
                   'results': results, 'reproduction_check': repro, 'minutes': (time.perf_counter() - t0) / 60,
                   'read_guard': {'test_file_reads': guard.reads, 'blocked_attempts': len(guard.blocked)},
                   'program_sha256': E.sha256(Path(__file__)), 'thresholds_chosen_here': False, 'weights_updated': False}
        E.atomic_json(folder / 'summary.json', summary)
        log(f'MODEL {kind} {summary["status"]} | {summary["minutes"]:.0f} min')
        del models

    if MODE == 'FULL':
        table(log)
        log('STATUS = JPEG19_FULL_PASSED | send reports\\run_log_FULL.txt')
    else:
        log("STATUS = JPEG19_SMOKE_PASSED | now set MODE = 'FULL' (the log above shows the time per image)")


def main():
    require(MODE in ('SMOKE', 'FULL'), "MODE must be 'SMOKE' or 'FULL'")
    require(set(MODELS) <= {'new', 'old'} and MODELS, "MODELS must contain 'new' and/or 'old'")
    (HERE / 'reports').mkdir(exist_ok=True)
    log = E.Logger(HERE / 'reports' / f'run_log_{MODE}.txt')
    log('STAGE19 JPEG ROBUSTNESS (IMD2020 Test, final and previous models) |', MODE, '|',
        datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    try:
        run(log)
    except BaseException as error:
        E.atomic_json(HERE / 'reports' / f'failure_{MODE}.json', {'status': 'JPEG19_FAILED', 'error': str(error),
                                                                  'traceback': traceback.format_exc()})
        log('STATUS = JPEG19_FAILED |', error)
        raise


if __name__ == '__main__':
    main()
