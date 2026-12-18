"""22_ORIG_CONTROL - control run for the second paper: the SAME recipe as q95_r34_seed2026_FULL100,
but trained on the ORIGINAL files (TIF / BMP / PNG / original JPG) instead of the q95 re-saved files.
Run in Python IDLE with F5.

Order:  MODE = 'SMOKE' (about 10 min, must pass)  ->  MODE = 'FULL' (about 20-25 h, GPU free the whole time).
If FULL is interrupted (power cut, restart): same settings + RESUME = True.

Folder layout (this file in its own folder next to 10_Q95_TRAIN):
    IMD2020بري فاينل\\03_TRAIN\\  04_JOINT\\  10_Q95_TRAIN\\TRAIN_Q95.py      (used unchanged, imported)
    IMD2020بري فاينل\\22_ORIG_CONTROL\\TRAIN_ORIG_CONTROL.py                 (this file)
Reports and checkpoints are written inside 22_ORIG_CONTROL (nothing is written on D:).

The ONLY difference from q95_r34_seed2026_FULL100:
  Images are read from 'source_path' of q95_manifest.csv (the original files) instead of 'image_path'.
  This is the file version that the previous model (Model-O) was trained on.
Kept IDENTICAL on purpose:
  - model r34 + SRM, initial38 start, seed 2026, 100 epochs max / min 40 / patience 15, micro batch, AMP, EMA
  - same frozen leakage-free Train/Validation rows, same masks (mask_path of the q95 manifest)
  - same order of Train images, same crops, flips and JPEG augmentation per image and epoch: every random choice
    is keyed on the q95 image name (row['key']), exactly as in the q95 run
  - JPEG augmentation code imported from TRAIN_Q95.py (p 0.5, quality 60-95)
  - selection rule (mean of CASIA and IMD2020 Validation macro F1 under Au pixel FP cap 1%).
    Validation is read from the ORIGINAL files too, as a researcher training on the original data would do.
Test: never in the read allowlist, never loaded. Test evaluation is a separate program after this run.
Decided before the run: the result is reported in the paper whatever it is.
"""
from collections import Counter
from datetime import datetime
from pathlib import Path
import csv
import json
import sys
import time
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
Q95_DIR = HERE.parent / '10_Q95_TRAIN'
sys.path.insert(0, str(Q95_DIR))

# ============================== SETTINGS (edit only these)
MODE = 'FULL'        # 'SMOKE' first, then 'FULL' (for EACH seed)
RESUME = False         # True only to continue an interrupted FULL run
MICRO_BATCH = 4        # must match the q95 run (if CUDA runs out of memory set 2; effective batch stays 8)
SEED = 2028            # 2026 (done), 2027, 2028: each matches q95_r34_seed<SEED>_FULL100
# ==============================
MODEL = 'r34'          # fixed: same as the q95 r34 runs

import TRAIN_Q95 as Q                     # same data root, manifest, JPEG augmentation, engines
E, T03, J = Q.E, Q.T03, Q.J
DATA_ROOT, MANIFEST = Q.DATA_ROOT, Q.MANIFEST
CKPT_ROOT = HERE / 'checkpoints'
FULL, SMOKE = Q.FULL, Q.SMOKE
COMPARE_RUN = f'q95_r34_seed{SEED}_FULL100'


# ------------------------------------------------------------------ data: original files from q95_manifest.csv
def load_original_rows():
    E.require(MANIFEST.is_file(), 'q95_manifest.csv not found: ' + str(MANIFEST))
    with MANIFEST.open(encoding='utf-8', newline='') as fh:
        all_rows = list(csv.DictReader(fh))
    E.require(len(all_rows) == 14809, f'Unexpected manifest size {len(all_rows)} (expected 14809)')
    rows = {'train': [], 'val': []}
    for r in all_rows:
        if r['split'] == 'test':
            continue                                   # Test rows never enter the allowlist
        E.require(r['split'] in ('train', 'validation'), 'Unknown split: ' + r['split'])
        split = 'train' if r['split'] == 'train' else 'val'
        src = r['source_path']
        E.require(Path(src).is_absolute(), 'source_path must be absolute: ' + src)
        rows[split].append({'dataset': r['source'], 'split': split, 'group': r['group_id'],
                            'label': int(r['label']),
                            'image': src,                                        # ORIGINAL file (read)
                            'key': r['image_path'].replace('\\', '/'),           # q95 name (all random choices)
                            'mask': r['mask_path'].replace('\\', '/'),           # same masks as the q95 run
                            'width': int(r['width']), 'height': int(r['height']),
                            'tamper_type': r['tamper_type']})
    counts = Counter((r['dataset'], r['split']) for v in rows.values() for r in v)
    for k, n in Q.EXPECTED.items():
        E.require(counts[k] == n, f'Count {k}: expected {n}, found {counts[k]}')
    groups = {s: {r['group'] for r in v} for s, v in rows.items()}
    E.require(not (groups['train'] & groups['val']), 'Group found in both Train and Validation')
    return rows, dict(counts), E.sha256(MANIFEST)


class OrigTrainSet(J.TrainSet):
    """Same as TRAIN_Q95.JpegTrainSet, but the original file is read and every random choice uses row['key']."""
    def __getitem__(self, index):
        np = E.np
        row = self.rows[index]
        rgb, binary = self.reader.load(row)
        key = row['key']
        quality = Q.jpeg_quality_for(key, self.epoch, self.seed)
        if quality:
            rgb = Q.recompress(rgb, quality, self.reader.cv2)
        box = E.crop_box(row['width'], row['height'], key, self.epoch, self.seed)
        patch, mask, valid = E.make_patch(rgb, binary, box)
        label = int(np.any((mask > 0) & (valid > 0)))
        patch, mask, valid, turns, flip = E.augment_arrays(patch, mask, valid, key, self.epoch, self.seed)
        return {'image': patch, 'mask': mask, 'valid_mask': valid, 'label': label, 'parent_label': row['label'],
                'filename': key, 'box': box, 'rotation90': turns, 'flip': flip, 'jpeg_quality': quality}


def smoke_passed():
    for f in sorted((HERE / 'reports').glob(f'orig_{MODEL}_seed{SEED}_SMOKE_*/summary.json'), reverse=True):
        if json.loads(f.read_text(encoding='utf-8')).get('status') == 'JOINT_SMOKE_PASSED':
            return str(f.parent)
    return None


def main():
    E.require(MODE in ('SMOKE', 'FULL') and SEED in (2026, 2027, 2028), 'Check SETTINGS')
    smoke = MODE == 'SMOKE'
    E.require(not (smoke and RESUME), 'RESUME is only for FULL runs')
    settings = SMOKE if smoke else FULL
    run_name = (f'orig_{MODEL}_seed{SEED}_{MODE}' + (f'{settings["epochs"]}' if not smoke else '')
                + (datetime.now().strftime('_%Y%m%d_%H%M%S') if smoke else ''))
    report_dir = HERE / 'reports' / run_name; ckpt_dir = CKPT_ROOT / run_name
    if not smoke and not RESUME:
        E.require(not (report_dir / 'config.json').exists(),
                  f'{run_name} already exists. Use RESUME = True, or rename the old folders yourself.')
    report_dir.mkdir(parents=True, exist_ok=True); ckpt_dir.mkdir(parents=True, exist_ok=True)
    log = E.Logger(report_dir / 'run_log.txt')
    log('=' * 70)
    log('22_ORIG_CONTROL CASIA v2 + IMD2020 (ORIGINAL files) |', run_name, '|', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    log('Manifest   :', MANIFEST, '(source_path = original files)')
    log('Reports    :', report_dir)
    log('Checkpoints:', ckpt_dir)
    started = time.perf_counter()
    try:
        recipe_hashes = T03.verify_recipe()
        log('Recipe files (03_TRAIN/casia_recipe) verified (SHA256)')
        prerequisite = None
        if not smoke:
            prerequisite = smoke_passed()
            E.require(prerequisite is not None, 'Run MODE = "SMOKE" first (it must pass).')

        rows, counts, manifest_sha = load_original_rows()
        log(f"Manifest verified: Train CASIA {counts[('CASIA', 'train')]} + IMD {counts[('IMD2020', 'train')]} | "
            f"Validation CASIA {counts[('CASIA', 'val')]} + IMD {counts[('IMD2020', 'val')]} | Test not loaded")
        log('q95_manifest.csv SHA256:', manifest_sha)
        import cv2
        reader = Q.Q95Reader(DATA_ROOT, rows, cv2)      # same read gate; absolute source paths are allowed by name

        c_tr = [r for r in rows['train'] if r['dataset'] == 'CASIA']
        i_tr = [r for r in rows['train'] if r['dataset'] == 'IMD2020']
        c_va = [r for r in rows['val'] if r['dataset'] == 'CASIA']
        i_va = [r for r in rows['val'] if r['dataset'] == 'IMD2020']
        if smoke:
            c_tr = J.smoke_subset(c_tr, 8, 8); i_tr = J.smoke_subset(i_tr, 8, 8)
            c_va = J.smoke_subset(c_va, 4, 4); i_va = J.smoke_subset(i_va, 4, 4)
        # same order as the q95 run: sorted by dataset and q95 name
        train_rows = sorted(c_tr + i_tr, key=lambda r: (r['dataset'], r['key']))

        # self-check: the ORIGINAL formats must be present (otherwise this is not the control)
        fmt_train = Counter(Path(r['image']).suffix.lower() for r in rows['train'])
        fmt_val = Counter(Path(r['image']).suffix.lower() for r in rows['val'])
        log('Train formats     :', dict(fmt_train))
        log('Validation formats:', dict(fmt_val))
        E.require(set(fmt_train) - {'.jpg', '.jpeg'}, 'Only JPEG files found: these are not the original files')
        probe = train_rows[0]; rgb, binary = reader.load(probe)
        E.require(rgb.shape[:2] == (probe['height'], probe['width']), 'Original size differs from manifest')
        log(f"Self-check on {probe['image']}: size {rgb.shape[1]}x{rgb.shape[0]}, random choices keyed on {probe['key']}")

        import torch, torchvision
        from torch import nn
        T03.MODEL = MODEL
        srm, recipe, tools = T03.load_casia_modules()
        make, state, count = T03.initial_state(torch, torchvision, nn, srm, log)

        def build_model(device):
            torch.manual_seed(SEED)
            model = make(); model.load_state_dict(state, strict=True)
            E.require(sum(p.numel() for p in model.parameters()) == count, 'Parameter count changed')
            return model.to(device)

        cfg = {'run_name': run_name,
               'dataset': 'CASIA v2 + IMD2020 (joint), ORIGINAL files (source_path); control for the q95 run',
               'data_root': str(DATA_ROOT), 'manifest_sha256': manifest_sha, 'model': MODEL,
               'encoder': 'ResNet34 ImageNet + initial38 rest',
               'parameters': count, 'seed': SEED, 'initialization_seed': 2026, 'smoke': smoke,
               'epochs': settings['epochs'], 'min_epochs': settings['min_epochs'], 'patience': settings['patience'],
               'threads': settings['threads'], 'prefetch': settings['prefetch'],
               'micro_batch': MICRO_BATCH, 'effective_batch': 8, 'AMP': 'fp16', 'EMA_decay': .999,
               'encoder_lr': recipe.LR_ENCODER, 'rest_lr': recipe.LR_REST, 'weight_decay': recipe.WEIGHT_DECAY,
               'sampling': 'plain union, each Train image once per epoch (no re-weighting)',
               'train_CASIA': len(c_tr), 'train_IMD': len(i_tr), 'validation_CASIA': len(c_va), 'validation_IMD': len(i_va),
               'train_formats': dict(fmt_train), 'validation_formats': dict(fmt_val),
               'selection': 'mean of CASIA and IMD2020 Validation macro F1, each at its own threshold under Au pixel FP cap '
                            '0.01; eligible only if both caps are met (EMA weights); Validation images are the ORIGINAL files',
               'random_choices_keyed_on': 'q95 image_path (identical crops, flips, JPEG augmentation and order to the q95 run)',
               'jpeg_augmentation': {'probability': Q.JPEG_PROBABILITY, 'quality_range': [Q.JPEG_Q_MIN, Q.JPEG_Q_MAX],
                                     'code': 'imported from 10_Q95_TRAIN/TRAIN_Q95.py'},
               'reading': 'both datasets: imd_engine.load_pair (PIL RGB; mask P->L, max over RGB channels, >127)',
               'comparison_model': COMPARE_RUN + ' (10_Q95_TRAIN): q95 files, otherwise identical',
               'casia_recipe_sha256': recipe_hashes, 'initial38_sha256': T03.INIT38_SHA256,
               'engine_sha256': E.sha256(Q.TRAIN03 / 'imd_engine.py'), 'joint_engine_sha256': E.sha256(Q.JOINT04 / 'joint_engine.py'),
               'train_q95_sha256': E.sha256(Q95_DIR / 'TRAIN_Q95.py'),
               'this_script_sha256': E.sha256(Path(__file__)), 'smoke_reference': prerequisite,
               'torch': str(torch.__version__), 'Test': 'never loaded'}
        log(f'Model {MODEL} | parameters {count:,} | seed {SEED} | epochs max {cfg["epochs"]} '
            f'(min {cfg["min_epochs"]}, patience {cfg["patience"]}) | JPEG aug p={Q.JPEG_PROBABILITY} Q{Q.JPEG_Q_MIN}-{Q.JPEG_Q_MAX}')
        if RESUME:
            saved = json.loads((report_dir / 'config.json').read_text(encoding='utf-8'))
            changed = sorted(k for k in set(saved) | set(cfg)
                             if k != 'smoke_reference' and saved.get(k) != cfg.get(k))
            E.require(set(changed) <= {'this_script_sha256'}, f'Settings changed since the interrupted run: {changed}')
            if changed:
                log('RESUME: script file changed (SETTINGS edit only). All other settings identical.')
                cfg['this_script_sha256'] = saved['this_script_sha256']
        J.TrainSet = OrigTrainSet
        summary = J.run(report_dir, ckpt_dir, cfg, build_model, train_rows, {'CASIA': c_va, 'IMD2020': i_va},
                        reader, torch, recipe, tools, log, RESUME)
        v = summary['validation']
        log('-' * 70)
        log(f"STATUS = {summary['status']} | best epoch {summary['best_epoch']} | stop: {summary['stop_reason']}")
        for n in ('CASIA', 'IMD2020'):
            log(f"{n:8s} macro F1 {v[n]['macro_f1_constrained']:.4f} (thr {v[n]['threshold_constrained']:.3f}, "
                f"Au FP {v[n]['au_pixel_fp_rate_constrained']:.4f}) | AP {v[n]['macro_ap']:.4f} | AUC {v[n]['detection_auc']:.4f}")
        log(f'Reference run: {COMPARE_RUN} (q95 files, same seed and recipe)')
        log('NOTE: Validation files differ (original vs q95). The fair comparison is the Test program after this run.')
        log(f"Peak GPU memory {summary['peak_cuda_allocated_mib']:.0f} MiB | total {(time.perf_counter() - started) / 3600:.2f} h")
        log('Test: not evaluated.')
    except BaseException as error:
        E.atomic_json(report_dir / 'failure.json', {'status': 'ORIG_CONTROL_FAILED', 'error': str(error),
                                                    'traceback': traceback.format_exc()})
        log('STATUS = ORIG_CONTROL_FAILED |', error)
        raise


if __name__ == '__main__':
    main()
