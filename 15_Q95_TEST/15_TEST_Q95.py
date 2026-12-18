"""Stage15 - ONE-TIME Test of the final Q95 model, plus the fair 2 x 2 comparison with the old model.
Run in Python IDLE with F5.   MODE = 'SMOKE' (~15 min, a few images per part)  ->  MODE = 'FULL' (~6-7 h, overnight).
Run it ONLY when nothing else uses the GPU. A part that already passed is skipped, so after a crash press F5 again.

Everything is frozen BEFORE this program; nothing is chosen here:
  NEW model : stage12 B_R34x3_flip4 (q95_r34_seed2026/2027/2028_FULL100, 4 flips = 12 passes), thresholds from
              12_Q95_ENSEMBLE\\reports\\ens12_VALIDATION_*\\frozen_choice_Q95.json (stage13 TTA kept scale 1.0).
  OLD model : stage66 C_all6_flip4 (jointjpeg r18/r34 x 3 seeds, 24 passes), thresholds from
              08_JPEG_FINAL\\reports\\ens66_VALIDATION_*\\frozen_choice_JPEG.json.
  Test rows : the frozen leakage-free Test split in D:\\dataset\\CASIA2_IMD2020_Q95\\q95_manifest.csv
              (CASIA v2 906 Tp + 1507 Au, IMD2020 398 Tp + 82 Au). Same images, two file versions:
                q95      = the re-saved JPEG q95 files (D:\\dataset\\CASIA2_IMD2020_Q95\\test\\...)
                original = the original files (source_path: CASIA_Split_Original_v2 TIF/JPG/BMP, IMD2020 JPG/PNG)
              Same GT masks for both. Only the listed Test files can be opened (read gate).
  CASIA v1  : cross-dataset set (never used for training), via the stage60 inventory, CASIA thresholds.

Parts:
  new_q95_casia, new_q95_imd, new_orig_casia, new_orig_imd, new_v1,
  old_q95_casia, old_q95_imd, old_orig_casia, old_orig_imd
Check: old_orig_* should reproduce the old Test results of stage67 (test67_FULL) - reported, small decoder
differences (PIL here vs OpenCV in stage67) are allowed.
Reported (as stage67): macro pixel F1 at the frozen primary threshold (main number) and at 0.5, pooled F1, pixel AP,
block32 F1, zero-overlap, Au pixel FP, detection AUC, detection accuracy / balanced accuracy at the frozen threshold and
at 0.5, 95% bootstrap CI (IMD2020 clustered by original photo), per tamper type.

Put this file in   C:\\Users\\ASUS\\OneDrive\\Pictures\\IMD2020بري فاينل\\15_Q95_TEST\\15_TEST_Q95.py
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
BASE = HERE.parent
for p in (BASE / '03_TRAIN', BASE / '04_JOINT', BASE / '10_Q95_TRAIN'):
    sys.path.insert(0, str(p))

# ======================= SETTINGS
MODE = 'FULL'          # 'SMOKE' -> 'FULL'
PARTS = ('new_q95_casia', 'new_q95_imd', 'new_orig_casia', 'new_orig_imd', 'new_v1',
         'old_q95_casia', 'old_q95_imd', 'old_orig_casia', 'old_orig_imd')
V1_ROOT = Path(r'C:\Users\ASUS\OneDrive\Pictures\CASIA v1بري فاينل')
# =======================

FLIPS = ('id', 'h', 'v', 'hv')
NEW_REPORTS = BASE / '12_Q95_ENSEMBLE' / 'reports'
OLD_REPORTS = BASE / '08_JPEG_FINAL' / 'reports'
NEW_CKPT = BASE / '10_Q95_TRAIN' / 'checkpoints'
OLD_CKPT = BASE / '05_JOINT_JPEG' / 'checkpoints'
TEST67 = OLD_REPORTS / 'test67_FULL'
STAGE67 = BASE / '08_JPEG_FINAL' / '67_TEST_JPEG_FINAL.py'
STAGE60 = V1_ROOT / '2-evaluation' / '60_casia_v1_cross_dataset.py'


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    return m


S67 = module_at('stage67_for15', STAGE67)          # metrics, Collector, evaluate (its main() is not run)
E, T03 = S67.E, S67.T03
import TRAIN_Q95 as Q
require = E.require
read_json = S67.read_json


# ------------------------------------------------------------------ frozen choices
def frozen(kind):
    if kind == 'new':
        found = list(NEW_REPORTS.glob('ens12_VALIDATION_*/frozen_choice_Q95.json'))
        status = 'ENS12_VALIDATION_PASSED'; config = 'B_R34x3_flip4'
    else:
        found = list(OLD_REPORTS.glob('ens66_VALIDATION_*/frozen_choice_JPEG.json'))
        status = 'ENS66_VALIDATION_PASSED'; config = 'C_all6_flip4'
    require(len(found) == 1, f'Expected one {kind} frozen choice, found {len(found)}')
    require(read_json(found[0].parent / 'summary.json').get('status') == status, f'{kind} validation did not pass')
    c = read_json(found[0]); require(c['config'] == config, f'Unexpected {kind} config {c["config"]}')
    return found[0], c


def load_models(kind, choice, torch, torchvision, nn, srm, log, device):
    makers = {}
    models = {}
    members = {f'{m[0][0]}_{m[0][1]}' for m in choice['members']}          # only the models of the frozen config
    require(len(choice['members']) == (12 if kind == 'new' else 24), f'Unexpected number of {kind} passes')
    for key, info in sorted(choice['checkpoints'].items()):
        if key not in members:
            continue
        e, s = key.split('_'); s = int(s)
        if e not in makers:
            T03.MODEL = e
            make, _, count = T03.initial_state(torch, torchvision, nn, srm, log)
            makers[e] = (make, count)
        name = f'q95_{e}_seed{s}_FULL100' if kind == 'new' else f'jointjpeg_{e}_seed{s}_FULL'
        path = (NEW_CKPT if kind == 'new' else OLD_CKPT) / name / 'best_checkpoint.pt'
        require(E.sha256(path) == info['sha256'], 'Checkpoint differs from the frozen choice: ' + name)
        saved = torch.load(path, map_location='cpu', weights_only=True)
        require(saved.get('purpose') == 'JOINT_CASIA_IMD_NATIVE_BEST_EMA' and saved.get('epoch') == info['epoch'], 'Wrong checkpoint')
        model = makers[e][0](); model.load_state_dict(saved['model_state_dict'], strict=True); del saved
        require(sum(p.numel() for p in model.parameters()) == makers[e][1], 'Parameter count changed')
        models[(e, s)] = model.to(device).eval()
        log(f'Loaded {kind}: {name} | epoch {info["epoch"]} | SHA256 matches')
    require(len(models) == (3 if kind == 'new' else 6), f'Wrong number of {kind} models')
    return models


def ensemble(models, rgb, device, torch):
    total, det, n = None, 0.0, 0
    for key in sorted(models):
        for kind in FLIPS:
            lg, d = S67.infer(models[key], S67.flip(rgb, kind), device, torch)
            lg = S67.flip(lg, kind)
            total = lg.astype(np.float64) if total is None else total + lg
            det += d; n += 1
    return (total / n).astype(np.float32), det / n


# ------------------------------------------------------------------ Test rows and read gate
class TestGuard:
    """Only the listed Test files (images in the chosen version + GT masks) can be opened."""
    def __init__(self, root, rows):
        self.root = Path(root).resolve(); self.reads = 0; self.blocked = []
        self.allowed = {(self.root / r['image']).resolve() for r in rows} | \
                       {(self.root / r['mask']).resolve() for r in rows if r['mask']}

    def path(self, relative):
        p = (self.root / relative).resolve()
        if p not in self.allowed:
            self.blocked.append(str(p)); raise RuntimeError('Blocked read: ' + str(p))
        self.reads += 1
        return p


def test_rows(dataset, version):
    import csv
    with Q.MANIFEST.open(encoding='utf-8', newline='') as fh:
        rows = [r for r in csv.DictReader(fh) if r['split'] == 'test' and r['source'] == dataset]
    expected = {'CASIA': 2413, 'IMD2020': 480}[dataset]
    require(len(rows) == expected, f'{dataset} Test rows {len(rows)} (expected {expected})')
    out = []
    for r in rows:
        image = r['image_path'].replace('\\', '/') if version == 'q95' else r['source_path']
        out.append({'image': image, 'mask': r['mask_path'].replace('\\', '/'), 'label': int(r['label']),
                    'width': int(r['width']), 'height': int(r['height']), 'group': r['group_id'],
                    'kind': r['tamper_type'] if r['label'] == '1' else '', 'name': r['filename']})
    if version == 'original':
        require(all(Path(o['image']).is_absolute() for o in out), 'Original paths must be absolute')
    return out


def part_done(part):
    f = HERE / 'reports' / 'test15_FULL' / part / 'summary.json'
    return f.is_file() and read_json(f).get('status') == 'PART_PASSED'


def run(log):
    T03.verify_recipe()
    new_path, new_choice = frozen('new'); old_path, old_choice = frozen('old')
    log('NEW frozen choice:', new_path.parent.name, '|', new_choice['config'])
    log('OLD frozen choice:', old_path.parent.name, '|', old_choice['config'])
    todo = [p for p in PARTS if MODE == 'SMOKE' or not part_done(p)]
    for p in PARTS:
        if p not in todo:
            log(f'Part {p}: already passed - skipped (one run only)')
    if not todo:
        log('All parts already done.'); return finish(log)
    root = HERE / 'reports' / ('test15_FULL' if MODE == 'FULL' else datetime.now().strftime('test15_SMOKE_%Y%m%d_%H%M%S'))

    import cv2, torch, torchvision
    from torch import nn
    srm, recipe, tools = T03.load_casia_modules()
    device = E.setup_cuda(torch, 2026)
    loaded = {}

    def models_for(kind):
        if kind not in loaded:
            for k in list(loaded):
                del loaded[k]
            gc.collect(); torch.cuda.empty_cache()
            loaded[kind] = load_models(kind, new_choice if kind == 'new' else old_choice, torch, torchvision, nn, srm, log, device)
        return loaded[kind]

    def progress(part, i, n, t0):
        if i == 0 or (i + 1) % 50 == 0 or i + 1 == n:
            el = (time.perf_counter() - t0) / 60
            log(f'  {part} {i + 1}/{n} | {el:.1f} min | about {el / (i + 1) * (n - i - 1):.0f} min left')
        if (i + 1) % 100 == 0:
            gc.collect(); torch.cuda.empty_cache()

    for part in todo:
        kind = part.split('_')[0]
        choice = new_choice if kind == 'new' else old_choice
        thr = choice['frozen_per_dataset']
        models = models_for(kind)
        folder = root / part; folder.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter(); log('=' * 60, f'\nPART {part} | {MODE}')
        if part == 'new_v1':
            s60 = module_at('stage60_for15', STAGE60)
            e52 = module_at('ens52_for15', s60.CODE_DIR / '52_ensemble_tta.py')
            rows, excluded = s60.build_inventory(e52.native)
            if MODE == 'SMOKE':
                rows = s60.select_smoke(rows)
            col = S67.Collector(tools); notes = []
            log(f'CASIA v1 images: {len(rows)} {dict(Counter(r["tamper_type"] for r in rows))}')
            for i, row in enumerate(rows):
                rgb, gt = s60.read_pair(row, cv2, e52.native, notes)
                lg, dt = ensemble(models, rgb, device, torch)
                col.add(row['filename'], row['filename'], row['tamper_type'] if row['class'] == 'Tp' else '',
                        int(row['class'] == 'Tp'), lg, dt, gt > 0)
                progress(part, i, len(rows), t0)
            a, b = col.arrays(); np.savez_compressed(folder / 'histograms.npz', **a)
            results = S67.evaluate(a, b, thr['CASIA'], clustered=False)
            extra = {'excluded': excluded, 'non_binary_masks': notes}
        else:
            _, version, ds = part.split('_')
            dataset = 'CASIA' if ds == 'casia' else 'IMD2020'
            rows = test_rows(dataset, 'q95' if version == 'q95' else 'original')
            if MODE == 'SMOKE':
                rows = E.smoke_subset(rows, 3, 3)
            guard = TestGuard(Q.DATA_ROOT, rows)
            col = S67.Collector(tools)
            fmt = Counter(Path(r['image']).suffix.lower() for r in rows)
            log(f'{dataset} Test ({version} files): {len(rows)} images | formats {dict(fmt)}')
            for i, row in enumerate(rows):
                rgb, mask = E.load_pair(row, guard)
                lg, dt = ensemble(models, rgb, device, torch)
                col.add(row['name'], row['group'], row['kind'], row['label'], lg, dt, mask > 0)
                progress(part, i, len(rows), t0)
            require(not guard.blocked, 'Unexpected read attempt')
            a, b = col.arrays(); np.savez_compressed(folder / 'histograms.npz', **a)
            results = S67.evaluate(a, b, thr[dataset], clustered=(dataset == 'IMD2020'))
            extra = {'read_guard': {'test_file_reads': guard.reads, 'blocked_attempts': len(guard.blocked)},
                     'formats': dict(fmt)}
        summary = {'status': 'PART_PASSED' if MODE == 'FULL' else 'PART_SMOKE_PASSED', 'part': part, 'mode': MODE,
                   'model': choice['config'], 'results': results, 'minutes': (time.perf_counter() - t0) / 60,
                   'frozen_choice': str(new_path if kind == 'new' else old_path),
                   'program_sha256': E.sha256(Path(__file__)), 'thresholds_chosen_here': False, 'weights_updated': False, **extra}
        E.atomic_json(folder / 'summary.json', summary)
        r = results; df, d5 = r['detection_frozen'], r['detection_0.5']
        log(f"{part}: F1 {r['macro_f1_primary']:.4f} (CI {r['macro_f1_primary_CI95'][0]:.3f}-{r['macro_f1_primary_CI95'][1]:.3f}) "
            f"| F1@.5 {r['macro_f1_0.5']:.4f} | pooled@.5 {r['pooled_f1_0.5']:.4f} | AP {r['macro_AP']:.4f} | "
            f"block32 {r['block32_F1']:.4f} | AUC {r['detection_AUC']:.4f} | zero {r['zero_overlap']}/{r['tampered_images']}")
        log(f"   detection frozen {df['threshold']:.3f}: acc {df['accuracy']:.3f} bal {df['balanced_accuracy']:.3f} "
            f"Au flagged {df['Au_flagged']}/{df['Au_total']} Tp missed {df['Tp_missed']}/{df['Tp_total']} | at 0.5: "
            f"acc {d5['accuracy']:.3f} bal {d5['balanced_accuracy']:.3f} Au flagged {d5['Au_flagged']}/{d5['Au_total']}")
        for k, v in r.get('per_type', {}).items():
            log(f"   {k}: F1 {v['macro_f1_primary']:.4f} | pooled@.5 {v['pooled_f1_0.5']:.4f} | n {v['images']}")
        log(f'PART {part} {summary["status"]} | {summary["minutes"]:.0f} min')
    if MODE == 'FULL':
        finish(log)
    else:
        log("STATUS = TEST15_SMOKE_PASSED | now set MODE = 'FULL' (about 6-7 h, leave it overnight)")


def finish(log):
    if not all(part_done(p) for p in PARTS):
        log('Some parts are not finished yet - press F5 again to continue.'); return
    R = {p: read_json(HERE / 'reports' / 'test15_FULL' / p / 'summary.json')['results'] for p in PARTS}
    t67 = {}
    for p, key in (('v2_test', 'casia'), ('imd_test', 'imd'), ('v1', 'v1')):
        f = TEST67 / p / 'summary.json'
        if f.is_file():
            t67[key] = read_json(f)['results']['original']
    grid = {}
    for ds in ('casia', 'imd'):
        grid[ds] = {f'{m}_{v}': R[f'{m}_{v}_{ds}']['macro_f1_primary'] for m in ('new', 'old') for v in ('orig', 'q95')}
    repro = {ds: {'this_program_old_orig': R[f'old_orig_{ds}']['macro_f1_primary'],
                  'stage67': t67[ds]['macro_f1_primary'] if ds in t67 else None} for ds in ('casia', 'imd')}
    out = {'status': 'TEST15_FULL_PASSED', 'grid_macro_f1_primary': grid, 'old_reproduction_vs_stage67': repro,
           'v1': {'new': R['new_v1'], 'old_stage67': t67.get('v1')}, 'parts': R}
    E.atomic_json(HERE / 'reports' / 'test15_FULL' / 'summary.json', out)
    log('\n2 x 2 TABLE - macro pixel F1 at each model\'s own frozen primary threshold (Test)')
    for ds, name in (('casia', 'CASIA v2'), ('imd', 'IMD2020')):
        g = grid[ds]
        log(f'  {name:9s}            original files   q95 files')
        log(f'    old model (stage66)    {g["old_orig"]:.4f}          {g["old_q95"]:.4f}')
        log(f'    new model (stage12)    {g["new_orig"]:.4f}          {g["new_q95"]:.4f}')
    for ds in ('casia', 'imd'):
        r = repro[ds]
        log(f"  check old_orig_{ds} vs stage67: {r['this_program_old_orig']:.4f} vs "
            + (f"{r['stage67']:.4f}" if r['stage67'] is not None else 'not found'))
    v1n = R['new_v1']; v1o = t67.get('v1')
    log(f"  CASIA v1 (cross-dataset): new F1 {v1n['macro_f1_primary']:.4f}, pooled@.5 {v1n['pooled_f1_0.5']:.4f}, AUC "
        f"{v1n['detection_AUC']:.4f}" + (f" | old F1 {v1o['macro_f1_primary']:.4f}, pooled@.5 {v1o['pooled_f1_0.5']:.4f}, "
                                          f"AUC {v1o['detection_AUC']:.4f}" if v1o else ''))
    log('STATUS = TEST15_FULL_PASSED | send reports\\test15_FULL\\summary.json and run_log.txt')


def main():
    require(MODE in ('SMOKE', 'FULL'), "MODE must be 'SMOKE' or 'FULL'")
    (HERE / 'reports').mkdir(exist_ok=True)
    log = E.Logger(HERE / 'reports' / f'run_log_{MODE}.txt')
    log('STAGE15 ONE-TIME TEST |', MODE, '|', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    try:
        run(log)
    except BaseException as error:
        E.atomic_json(HERE / 'reports' / f'failure_{MODE}.json', {'status': 'TEST15_FAILED', 'error': str(error),
                                                                  'traceback': traceback.format_exc()})
        log('STATUS = TEST15_FAILED |', error)
        raise


if __name__ == '__main__':
    main()
