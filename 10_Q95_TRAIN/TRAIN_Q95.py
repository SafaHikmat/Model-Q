"""10_Q95_TRAIN - joint CASIA v2 + IMD2020 training on the NEW data (all images re-saved as JPEG q95).
Run in Python IDLE with F5.

Order:  MODE = 'SMOKE' (about 10 min, must pass)  ->  MODE = 'FULL'.
If FULL is interrupted (power cut, restart): same settings + RESUME = True.

Folder layout (put this file in its own folder next to 03_TRAIN and 04_JOINT):
    IMD2020بري فاينل\\03_TRAIN\\imd_engine.py, TRAIN_IMD.py, casia_recipe\\   (used unchanged, SHA256 checked)
    IMD2020بري فاينل\\04_JOINT\\joint_engine.py                              (used unchanged)
    IMD2020بري فاينل\\10_Q95_TRAIN\\TRAIN_Q95.py                              (this file)

WHAT CHANGES against the approved model (05_JOINT_JPEG):
  1. DATA: D:\\dataset\\CASIA2_IMD2020_Q95 (step 3c). Every image (Au and Tp, CASIA and IMD2020) was re-saved
     once from its original file as JPEG quality 95, 4:4:4, so all files share one quantization table.
     Same frozen leakage-free splits, same images, same masks.
     Validation images are now JPEG q95 too (before: original, uncompressed CASIA TIF).
  2. EPOCHS (pilot for the supervisor's 100-epoch request): max 100, min 40, patience 15.
     The cosine schedule is stretched over 100 epochs by the unchanged recipe.
  3. READING: both datasets are read with the same PIL rules (imd_engine.load_pair). Before, CASIA was read
     with cv2 from the materialized files with per-file SHA256; those hashes no longer apply to re-saved files.
     Instead the SHA256 of q95_manifest.csv is recorded.
WHAT DOES NOT CHANGE: ResNet18+SRM (or ResNet34+SRM), initial38 start, seed, crops, dihedral augmentation,
  JPEG augmentation (p 0.5, quality 60-95, same hash 'jpeg05'), loss, optimizer, AMP, EMA, effective batch 8,
  native tiled Validation, selection rule (mean of CASIA and IMD2020 Validation macro F1 under Au pixel FP cap 1%).
Test: never in the read allowlist, never loaded.
"""
from collections import Counter
from datetime import datetime
from pathlib import Path
import csv
import hashlib
import json
import sys
import time
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
TRAIN03 = HERE.parent / '03_TRAIN'
JOINT04 = HERE.parent / '04_JOINT'
sys.path.insert(0, str(TRAIN03)); sys.path.insert(0, str(JOINT04))

# ============================== SETTINGS (edit only these)
MODE = 'FULL'         # 'SMOKE' first, then 'FULL'
RESUME = False         # True only to continue an interrupted FULL run
MODEL = 'r34'          # 'r18' (pilot) or 'r34'
SEED = 2028            # 2026 for the pilot
MICRO_BATCH = 4        # if CUDA runs out of memory set 2 (effective batch stays 8)
DATA_ROOT = Path(r'D:\dataset\CASIA2_IMD2020_Q95')     # read only
# ==============================

MANIFEST = DATA_ROOT / 'q95_manifest.csv'
JPEG_PROBABILITY = 0.5
JPEG_Q_MIN, JPEG_Q_MAX = 60, 95
EXPECTED = {('CASIA', 'train'): 8837, ('IMD2020', 'train'): 1711,
            ('CASIA', 'val'): 1135, ('IMD2020', 'val'): 233}
CKPT_ROOT = HERE / 'checkpoints'
FULL = dict(epochs=100, min_epochs=40, patience=15, threads=4, prefetch=4)
SMOKE = dict(epochs=2, min_epochs=1, patience=1, threads=2, prefetch=4)

import imd_engine as E
import TRAIN_IMD as T03
import joint_engine as J


# ------------------------------------------------------------------ data from q95_manifest.csv
def load_q95_rows():
    E.require(MANIFEST.is_file(), 'q95_manifest.csv not found: ' + str(MANIFEST))
    with MANIFEST.open(encoding='utf-8', newline='') as fh:
        all_rows = list(csv.DictReader(fh))
    E.require(len(all_rows) == 14809, f'Unexpected manifest size {len(all_rows)} (expected 14809)')
    rows = {'train': [], 'val': []}
    for r in all_rows:
        if r['split'] == 'test':
            continue                                   # Test rows never enter the allowlist
        split = 'train' if r['split'] == 'train' else 'val'
        E.require(r['split'] in ('train', 'validation'), 'Unknown split: ' + r['split'])
        rows[split].append({'dataset': r['source'], 'split': split, 'group': r['group_id'],
                            'label': int(r['label']), 'image': r['image_path'].replace('\\', '/'),
                            'mask': r['mask_path'].replace('\\', '/'),
                            'width': int(r['width']), 'height': int(r['height']),
                            'tamper_type': r['tamper_type']})
    counts = Counter((r['dataset'], r['split']) for v in rows.values() for r in v)
    for k, n in EXPECTED.items():
        E.require(counts[k] == n, f'Count {k}: expected {n}, found {counts[k]}')
    groups = {s: {r['group'] for r in v} for s, v in rows.items()}
    E.require(not (groups['train'] & groups['val']), 'Group found in both Train and Validation')
    return rows, dict(counts), E.sha256(MANIFEST)


class Q95Reader:
    """One read gate (imd_engine.ReadGuard) for both datasets. Only Train/Validation files can be opened."""
    def __init__(self, root, rows, cv2):
        self.guard = E.ReadGuard(root, rows); self.cv2 = cv2

    def load(self, row):
        return E.load_pair(row, self.guard)

    def summary(self):
        g = self.guard.summary()
        return {'train_reads': g['train_file_reads'], 'validation_reads': g['validation_file_reads'],
                'test_file_reads': 0, 'blocked_attempts': g['blocked_attempts']}


# ------------------------------------------------------------------ JPEG augmentation (copied unchanged from 05_JOINT_JPEG)
def jpeg_quality_for(name, epoch, seed):
    token = hashlib.sha256(f'jpeg05:{seed}:{epoch}:{name}'.encode('utf-8')).digest()
    if token[0] >= int(256 * JPEG_PROBABILITY):
        return 0
    return JPEG_Q_MIN + token[1] % (JPEG_Q_MAX - JPEG_Q_MIN + 1)


def recompress(rgb, quality, cv2):
    ok, buf = cv2.imencode('.jpg', E.np.ascontiguousarray(rgb[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    E.require(bool(ok), 'JPEG encoding failed')
    out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    E.require(out is not None and out.shape == rgb.shape, 'JPEG decoding changed the image size')
    return E.np.ascontiguousarray(out[:, :, ::-1])


class JpegTrainSet(J.TrainSet):
    def __getitem__(self, index):
        np = E.np
        row = self.rows[index]
        rgb, binary = self.reader.load(row)
        quality = jpeg_quality_for(row['image'], self.epoch, self.seed)
        if quality:
            rgb = recompress(rgb, quality, self.reader.cv2)
        box = E.crop_box(row['width'], row['height'], row['image'], self.epoch, self.seed)
        patch, mask, valid = E.make_patch(rgb, binary, box)
        label = int(np.any((mask > 0) & (valid > 0)))
        patch, mask, valid, turns, flip = E.augment_arrays(patch, mask, valid, row['image'], self.epoch, self.seed)
        return {'image': patch, 'mask': mask, 'valid_mask': valid, 'label': label, 'parent_label': row['label'],
                'filename': row['image'], 'box': box, 'rotation90': turns, 'flip': flip, 'jpeg_quality': quality}


def smoke_passed():
    for f in sorted((HERE / 'reports').glob(f'q95_{MODEL}_seed*_SMOKE_*/summary.json'), reverse=True):
        if json.loads(f.read_text(encoding='utf-8')).get('status') == 'JOINT_SMOKE_PASSED':
            return str(f.parent)
    return None


def main():
    E.require(MODE in ('SMOKE', 'FULL') and MODEL in ('r18', 'r34') and SEED in (2026, 2027, 2028), 'Check SETTINGS')
    smoke = MODE == 'SMOKE'
    E.require(not (smoke and RESUME), 'RESUME is only for FULL runs')
    settings = SMOKE if smoke else FULL
    run_name = (f'q95_{MODEL}_seed{SEED}_{MODE}' + (f'{settings["epochs"]}' if not smoke else '')
                + (datetime.now().strftime('_%Y%m%d_%H%M%S') if smoke else ''))
    report_dir = HERE / 'reports' / run_name; ckpt_dir = CKPT_ROOT / run_name
    if not smoke and not RESUME:
        E.require(not (report_dir / 'config.json').exists(),
                  f'{run_name} already exists. Use RESUME = True, or rename the old folders yourself.')
    report_dir.mkdir(parents=True, exist_ok=True); ckpt_dir.mkdir(parents=True, exist_ok=True)
    log = E.Logger(report_dir / 'run_log.txt')
    log('=' * 70)
    log('10_Q95_TRAIN CASIA v2 + IMD2020 (all JPEG q95) |', run_name, '|', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    log('Data       :', DATA_ROOT)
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

        rows, counts, manifest_sha = load_q95_rows()
        log(f"Manifest verified: Train CASIA {counts[('CASIA', 'train')]} + IMD {counts[('IMD2020', 'train')]} | "
            f"Validation CASIA {counts[('CASIA', 'val')]} + IMD {counts[('IMD2020', 'val')]} | Test not loaded")
        log('q95_manifest.csv SHA256:', manifest_sha)
        import cv2
        reader = Q95Reader(DATA_ROOT, rows, cv2)

        c_tr = [r for r in rows['train'] if r['dataset'] == 'CASIA']
        i_tr = [r for r in rows['train'] if r['dataset'] == 'IMD2020']
        c_va = [r for r in rows['val'] if r['dataset'] == 'CASIA']
        i_va = [r for r in rows['val'] if r['dataset'] == 'IMD2020']
        if smoke:
            c_tr = J.smoke_subset(c_tr, 8, 8); i_tr = J.smoke_subset(i_tr, 8, 8)
            c_va = J.smoke_subset(c_va, 4, 4); i_va = J.smoke_subset(i_va, 4, 4)
        train_rows = sorted(c_tr + i_tr, key=lambda r: (r['dataset'], r['image']))

        # self-check: every image read must be JPEG (no TIF/BMP/PNG left)
        E.require(all(r['image'].lower().endswith('.jpg') for r in train_rows + c_va + i_va), 'Non-JPEG image in data')
        probe = train_rows[0]; rgb, binary = reader.load(probe)
        jpg = recompress(rgb, 75, cv2)
        E.require(jpg.shape == rgb.shape, 'JPEG self-check failed')
        log(f"Self-check on {probe['image']}: size {rgb.shape[1]}x{rgb.shape[0]}, JPEG aug works")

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

        cfg = {'run_name': run_name, 'dataset': 'CASIA v2 + IMD2020 (joint), all images JPEG q95 4:4:4 (step 3c)',
               'data_root': str(DATA_ROOT), 'manifest_sha256': manifest_sha, 'model': MODEL,
               'encoder': 'ResNet18 ImageNet (initial38)' if MODEL == 'r18' else 'ResNet34 ImageNet + initial38 rest',
               'parameters': count, 'seed': SEED, 'initialization_seed': 2026, 'smoke': smoke,
               'epochs': settings['epochs'], 'min_epochs': settings['min_epochs'], 'patience': settings['patience'],
               'threads': settings['threads'], 'prefetch': settings['prefetch'],
               'micro_batch': MICRO_BATCH, 'effective_batch': 8, 'AMP': 'fp16', 'EMA_decay': .999,
               'encoder_lr': recipe.LR_ENCODER, 'rest_lr': recipe.LR_REST, 'weight_decay': recipe.WEIGHT_DECAY,
               'sampling': 'plain union, each Train image once per epoch (no re-weighting)',
               'train_CASIA': len(c_tr), 'train_IMD': len(i_tr), 'validation_CASIA': len(c_va), 'validation_IMD': len(i_va),
               'selection': 'mean of CASIA and IMD2020 Validation macro F1, each at its own threshold under Au pixel FP cap '
                            '0.01; eligible only if both caps are met (EMA weights); Validation images are JPEG q95 files',
               'jpeg_augmentation': {'probability': JPEG_PROBABILITY, 'quality_range': [JPEG_Q_MIN, JPEG_Q_MAX],
                                     'applied_to': 'whole Train parent image before the 512 crop, in memory (OpenCV)',
                                     'hash': "sha256('jpeg05:{seed}:{epoch}:{image}')", 'masks_changed': False,
                                     'validation_or_test_compressed_again': False},
               'reading': 'both datasets: imd_engine.load_pair (PIL RGB; mask P->L, max over RGB channels, >127)',
               'comparison_model': f'jointjpeg_{MODEL}_seed{SEED}_FULL (05_JOINT_JPEG): original files, 40 epochs',
               'casia_recipe_sha256': recipe_hashes, 'initial38_sha256': T03.INIT38_SHA256,
               'engine_sha256': E.sha256(TRAIN03 / 'imd_engine.py'), 'joint_engine_sha256': E.sha256(JOINT04 / 'joint_engine.py'),
               'this_script_sha256': E.sha256(Path(__file__)), 'smoke_reference': prerequisite,
               'torch': str(torch.__version__), 'Test': 'never loaded'}
        log(f'Model {MODEL} | parameters {count:,} | seed {SEED} | epochs max {cfg["epochs"]} '
            f'(min {cfg["min_epochs"]}, patience {cfg["patience"]}) | JPEG aug p={JPEG_PROBABILITY} Q{JPEG_Q_MIN}-{JPEG_Q_MAX}')
        if RESUME:
            # Editing the SETTINGS lines (e.g. RESUME = True) changes this file's SHA256.
            # Allow ONLY that difference; every other setting must be identical to the interrupted run.
            saved = json.loads((report_dir / 'config.json').read_text(encoding='utf-8'))
            changed = sorted(k for k in set(saved) | set(cfg)
                             if k != 'smoke_reference' and saved.get(k) != cfg.get(k))
            E.require(set(changed) <= {'this_script_sha256'}, f'Settings changed since the interrupted run: {changed}')
            if changed:
                log(f"RESUME: script file changed (SETTINGS edit only). Current SHA256 {cfg['this_script_sha256'][:16]}..., "
                    f"original {saved['this_script_sha256'][:16]}... kept in config. All other settings identical.")
                cfg['this_script_sha256'] = saved['this_script_sha256']
        J.TrainSet = JpegTrainSet
        summary = J.run(report_dir, ckpt_dir, cfg, build_model, train_rows, {'CASIA': c_va, 'IMD2020': i_va},
                        reader, torch, recipe, tools, log, RESUME)
        v = summary['validation']
        log('-' * 70)
        log(f"STATUS = {summary['status']} | best epoch {summary['best_epoch']} | stop: {summary['stop_reason']}")
        for n in ('CASIA', 'IMD2020'):
            log(f"{n:8s} macro F1 {v[n]['macro_f1_constrained']:.4f} (thr {v[n]['threshold_constrained']:.3f}, "
                f"Au FP {v[n]['au_pixel_fp_rate_constrained']:.4f}) | AP {v[n]['macro_ap']:.4f} | AUC {v[n]['detection_auc']:.4f}")
        log('Reference (05_JOINT_JPEG r18 seed2026, original files, 40 epochs): best epoch 37, mean Validation F1 0.6057')
        log('NOTE: Validation data changed (q95 files), so compare carefully; the fair comparison is on Test files later.')
        log(f"Peak GPU memory {summary['peak_cuda_allocated_mib']:.0f} MiB | total {(time.perf_counter() - started) / 3600:.2f} h")
        log('Test: not evaluated.')
    except BaseException as error:
        E.atomic_json(report_dir / 'failure.json', {'status': 'Q95_TRAIN_FAILED', 'error': str(error),
                                                    'traceback': traceback.format_exc()})
        log('STATUS = Q95_TRAIN_FAILED |', error)
        raise


if __name__ == '__main__':
    main()
