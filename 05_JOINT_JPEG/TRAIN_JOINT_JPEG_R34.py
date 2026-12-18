"""05_JOINT_JPEG (ResNet34) - the same JPEG-augmented joint training as TRAIN_JOINT_JPEG.py, with the ResNet34 encoder.
Run in Python IDLE with F5.

Why (2026-11-17): the earlier final models used 3 x ResNet18 + 3 x ResNet34. The JPEG-augmented models exist only as
ResNet18 (seeds 2026/2027/2028). These three ResNet34 runs give the same 18+34 structure, in case the supervisor
approves the JPEG-augmented joint model as the main model. If not, they stay unused.
The ONLY difference from TRAIN_JOINT_JPEG.py is MODEL_NAME = 'r34' (ResNet34 encoder, built exactly as in
03_TRAIN / CASIA stage55: ImageNet ResNet34 encoder + initial38 decoder/heads/SRM branch). Same data, same JPEG plan
(same hash, so the same images get the same JPEG quality as in the ResNet18 run of the same seed), same schedule.
Use RUN_R34_JPEG_SEEDS.py to train the three seeds one after the other.

---- original description of TRAIN_JOINT_JPEG.py (ResNet18) ----

Order:  MODE = 'SMOKE' (about 10 min)  ->  MODE = 'FULL' (about 10-12 h).
If FULL is interrupted: same settings + RESUME = True.

Why: stage63 showed that CASIA v2 Validation macro F1 of the CASIA-only model falls from 0.757 to 0.201 after one
mild re-compression (JPEG quality 95) and to 0.014 at quality 85 (joint model: 0.748 -> 0.359 -> 0.088).
CASIA v1 images are JPEG (median quality 84; copy-move mostly 75). The model depends on fragile compression traces.

ONE controlled change against 04_JOINT (joint_r18_seed2026_FULL): JPEG augmentation of the Train images.
Everything else is identical and reused, unchanged, from 04_JOINT / 03_TRAIN (SHA256 checked): ResNet18 + SRM,
initial38 start, seed 2026, data, crops, dihedral augmentation, loss, optimizer, schedule, AMP, EMA, 40 epochs,
native tiled Validation on ORIGINAL (uncompressed) CASIA v2 and IMD2020 Validation, same selection rule.

JPEG augmentation (predeclared 2026-11-10, before any result of this stage was seen):
  for every Train image in every epoch, a deterministic hash of (seed, epoch, image name) decides:
    with probability 0.5 the WHOLE parent image is JPEG-encoded and decoded in memory (OpenCV, quality drawn
    uniformly from 60..95) BEFORE the 512 crop is taken; otherwise the image is used unchanged.
  Masks, valid masks and labels are never changed. No file is written. Validation and Test are never compressed.
Evaluation afterwards (predeclared): stage63 (CASIA v2 Validation at Q95/85/75/65) and stage62-style CASIA v1
test, comparing this model with joint_r18_seed2026_FULL (same seed, same data, no JPEG augmentation).
"""
from collections import Counter
from datetime import datetime
from pathlib import Path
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
MODE = 'SMOKE'       # 'SMOKE' first (once); the FULL runs are started by RUN_R34_JPEG_SEEDS.py
RESUME = False         # True only to continue an interrupted FULL run
MICRO_BATCH = 4
SEED = 2026            # 2026 / 2027 / 2028
MODEL_NAME = 'r34'     # fixed for this file
CASIA_ORIGINAL = Path(r'D:\dataset\CASIA_Split_Original_v2')          # read only
GEOMETRY_CSV = Path(r'C:\Users\ASUS\OneDrive\Documents\فاينل\original\04_Approved_Networks_Original_20261025_171356_341199'
                    r'\Dataset_Metadata\preprocessing_geometry_and_fidelity.csv')
# ==============================

JPEG_PROBABILITY = 0.5
JPEG_Q_MIN, JPEG_Q_MAX = 60, 95
NATIVE45_SHA256 = 'dcbc632dd41669e7dc056d4f76af445a0c2c7aea52d55fe06e8d971a45e0f2a0'   # CASIA pinned copy
CKPT_ROOT = HERE / 'checkpoints'
FULL = dict(epochs=40, min_epochs=12, patience=8, threads=4, prefetch=4)
SMOKE = dict(epochs=2, min_epochs=1, patience=1, threads=2, prefetch=4)

import imd_engine as E
import TRAIN_IMD as T03
import joint_engine as J


def jpeg_quality_for(name, epoch, seed):
    """0 = keep the image; otherwise the JPEG quality (60..95). Deterministic and independent of crop/flip hashes."""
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
    """Exactly joint_engine.TrainSet, plus whole-image JPEG re-compression before the crop."""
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


def jpeg_plan(train_rows, epochs, seed):
    """Audit of the predeclared plan over all epochs (no image is read)."""
    qualities = [jpeg_quality_for(r['image'], e, seed) for e in range(1, epochs + 1) for r in train_rows]
    used = [q for q in qualities if q]
    per_dataset = {}
    for d in ('CASIA', 'IMD2020'):
        names = [r['image'] for r in train_rows if r['dataset'] == d]
        n = sum(1 for e in range(1, epochs + 1) for name in names if jpeg_quality_for(name, e, seed))
        per_dataset[d] = n / max(1, len(names) * epochs)
    return {'views': len(qualities), 'compressed_share': len(used) / len(qualities),
            'compressed_share_by_dataset': per_dataset,
            'quality_min': min(used), 'quality_max': max(used), 'quality_mean': sum(used) / len(used),
            'quality_histogram': dict(sorted(Counter(used).items()))}


def smoke_passed():
    for f in sorted((HERE / 'reports').glob(f'jointjpeg_{MODEL_NAME}_seed*_SMOKE_*/summary.json'), reverse=True):
        if json.loads(f.read_text(encoding='utf-8')).get('status') == 'JOINT_SMOKE_PASSED':
            return str(f.parent)
    return None


def main():
    E.require(MODE in ('SMOKE', 'FULL') and SEED in (2026, 2027, 2028) and MODEL_NAME == 'r34', 'Check SETTINGS')
    smoke = MODE == 'SMOKE'
    E.require(not (smoke and RESUME), 'RESUME is only for FULL runs')
    run_name = f'jointjpeg_{MODEL_NAME}_seed{SEED}_{MODE}' + (datetime.now().strftime('_%Y%m%d_%H%M%S') if smoke else '')
    report_dir = HERE / 'reports' / run_name; ckpt_dir = CKPT_ROOT / run_name
    if not smoke and not RESUME:
        E.require(not (report_dir / 'config.json').exists(),
                  f'{run_name} already exists. Use RESUME = True, or rename the old folders yourself.')
    report_dir.mkdir(parents=True, exist_ok=True); ckpt_dir.mkdir(parents=True, exist_ok=True)
    log = E.Logger(report_dir / 'run_log.txt')
    log('=' * 70)
    log('05_JOINT_JPEG (ResNet34) CASIA v2 + IMD2020 + JPEG augmentation |', run_name, '|', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    log('Reports    :', report_dir)
    log('Checkpoints:', ckpt_dir)
    started = time.perf_counter()
    try:
        recipe_hashes = T03.verify_recipe()
        native_file = JOINT04 / 'casia_native' / 'native_inputs45.py'
        E.require(E.sha256(native_file) == NATIVE45_SHA256, 'native_inputs45.py differs from the CASIA pinned copy')
        log('Recipe files (03_TRAIN/casia_recipe) and CASIA native_inputs45.py verified (SHA256)')
        prerequisite = None
        if not smoke:
            prerequisite = smoke_passed()
            E.require(prerequisite is not None, 'Run MODE = "SMOKE" first (it must pass).')

        imd_root, imd_rows, split_summary = E.load_split(T03.SPLIT_DIR)
        native = T03.module_at('native_inputs45', native_file)
        casia_rows, casia_counts = J.load_casia(native, CASIA_ORIGINAL, GEOMETRY_CSV)
        imd_rows = J.tag_imd(imd_rows)
        log(f"CASIA v2 frozen split verified: Train {len(casia_rows['train'])} | Validation {len(casia_rows['val'])} | Test not loaded")
        log(f"IMD2020 frozen split verified : Train {len(imd_rows['train'])} | Validation {len(imd_rows['val'])} | Test not loaded")
        import cv2
        reader = J.JointReader(native, CASIA_ORIGINAL, imd_root, casia_rows, imd_rows, cv2)

        if smoke:
            c_tr = J.smoke_subset(casia_rows['train'], 8, 8); i_tr = J.smoke_subset(imd_rows['train'], 8, 8)
            c_va = J.smoke_subset(casia_rows['val'], 4, 4); i_va = J.smoke_subset(imd_rows['val'], 4, 4)
        else:
            c_tr, i_tr, c_va, i_va = casia_rows['train'], imd_rows['train'], casia_rows['val'], imd_rows['val']
        train_rows = sorted(c_tr + i_tr, key=lambda r: (r['dataset'], r['image']))
        settings = SMOKE if smoke else FULL
        plan = jpeg_plan(train_rows, settings['epochs'], SEED)
        log(f"JPEG plan: {plan['compressed_share']*100:.1f}% of Train views compressed "
            f"(CASIA {plan['compressed_share_by_dataset']['CASIA']*100:.1f}%, IMD {plan['compressed_share_by_dataset']['IMD2020']*100:.1f}%), "
            f"quality {plan['quality_min']}-{plan['quality_max']} (mean {plan['quality_mean']:.1f})")
        E.atomic_json(report_dir / 'jpeg_plan.json', plan)

        # self-check of the augmentation on one real Train image (mask and size must not change)
        probe = train_rows[0]; rgb, binary = reader.load(probe)
        jpg = recompress(rgb, 75, cv2)
        E.require(jpg.shape == rgb.shape and jpg.dtype == rgb.dtype, 'JPEG self-check failed')
        log(f"JPEG self-check on {probe['image']}: mean |difference| at Q75 = {float(E.np.abs(jpg.astype(float) - rgb).mean()):.3f} grey levels")

        import torch, torchvision
        from torch import nn
        T03.MODEL = MODEL_NAME
        srm, recipe, tools = T03.load_casia_modules()
        make, state, count = T03.initial_state(torch, torchvision, nn, srm, log)

        def build_model(device):
            torch.manual_seed(SEED)
            model = make(); model.load_state_dict(state, strict=True)
            E.require(sum(p.numel() for p in model.parameters()) == count, 'Parameter count changed')
            return model.to(device)

        cfg = {'run_name': run_name, 'dataset': 'CASIA v2 + IMD2020 (joint) + JPEG augmentation', 'model': MODEL_NAME,
               'encoder': 'ResNet34 ImageNet + initial38 non-encoder (as 03_TRAIN / CASIA stage55)', 'parameters': count, 'seed': SEED, 'initialization_seed': 2026,
               'smoke': smoke, 'epochs': settings['epochs'], 'min_epochs': settings['min_epochs'],
               'patience': settings['patience'], 'threads': settings['threads'], 'prefetch': settings['prefetch'],
               'micro_batch': MICRO_BATCH, 'effective_batch': 8, 'AMP': 'fp16', 'EMA_decay': .999,
               'encoder_lr': recipe.LR_ENCODER, 'rest_lr': recipe.LR_REST, 'weight_decay': recipe.WEIGHT_DECAY,
               'sampling': 'plain union, each Train image once per epoch (no re-weighting)',
               'train_CASIA': len(c_tr), 'train_IMD': len(i_tr), 'validation_CASIA': len(c_va), 'validation_IMD': len(i_va),
               'selection': 'mean of CASIA and IMD2020 Validation macro F1, each at its own threshold under Au pixel FP cap '
                            '0.01; eligible only if both caps are met (EMA weights); Validation images NOT compressed',
               'jpeg_augmentation': {'probability': JPEG_PROBABILITY, 'quality_range': [JPEG_Q_MIN, JPEG_Q_MAX],
                                     'applied_to': 'whole Train parent image before the 512 crop, in memory (OpenCV)',
                                     'hash': "sha256('jpeg05:{seed}:{epoch}:{image}')", 'masks_changed': False,
                                     'validation_or_test_compressed': False},
               'comparison_model': f'jointjpeg_r18_seed{SEED}_FULL: identical except the ResNet18 encoder',
               'CASIA_reading': 'frozen v2 manifests, SHA256 per file, cv2 decode BGR->RGB, binary GT',
               'IMD_reading': 'frozen SPLIT.py CSVs, PIL RGB, mask P->L, max over RGB channels, >127',
               'split_sha256_IMD': {k: v['sha256'] for k, v in split_summary['splits'].items()},
               'casia_recipe_sha256': recipe_hashes, 'native_inputs45_sha256': NATIVE45_SHA256,
               'initial38_sha256': T03.INIT38_SHA256, 'engine_sha256': E.sha256(TRAIN03 / 'imd_engine.py'),
               'joint_engine_sha256': E.sha256(JOINT04 / 'joint_engine.py'),
               'this_script_sha256': E.sha256(Path(__file__)), 'smoke_reference': prerequisite,
               'torch': str(torch.__version__), 'Test': 'never loaded'}
        log(f'Model {MODEL_NAME} | parameters {count:,} | seed {SEED} | epochs {cfg["epochs"]} | JPEG p={JPEG_PROBABILITY} '
            f'Q{JPEG_Q_MIN}-{JPEG_Q_MAX}')
        J.TrainSet = JpegTrainSet          # the ONE change: joint_engine.run builds its Train set from this class
        summary = J.run(report_dir, ckpt_dir, cfg, build_model, train_rows, {'CASIA': c_va, 'IMD2020': i_va},
                        reader, torch, recipe, tools, log, RESUME)
        if summary['status'] == 'JOINT_FULL_PASSED':
            summary['jpeg_augmentation'] = cfg['jpeg_augmentation']; summary['jpeg_plan'] = plan
            E.atomic_json(report_dir / 'summary.json', summary)
        v = summary['validation']
        log('-' * 70)
        log(f"STATUS = {summary['status']} | best epoch {summary['best_epoch']} | stop: {summary['stop_reason']}")
        for n in ('CASIA', 'IMD2020'):
            log(f"{n:8s} macro F1 {v[n]['macro_f1_constrained']:.4f} (thr {v[n]['threshold_constrained']:.3f}, "
                f"Au FP {v[n]['au_pixel_fp_rate_constrained']:.4f}) | AP {v[n]['macro_ap']:.4f} | AUC {v[n]['detection_auc']:.4f}")
        log("Reference (ResNet18 + JPEG, mean of 3 seeds): CASIA 0.681 | IMD2020 0.518")
        log(f"Peak GPU memory {summary['peak_cuda_allocated_mib']:.0f} MiB | total {(time.perf_counter() - started) / 3600:.2f} h")
        log('Test: not evaluated. Next: stage66 (ensemble choice on Validation only).')
    except BaseException as error:
        E.atomic_json(report_dir / 'failure.json', {'status': 'JOINT_JPEG_FAILED', 'error': str(error),
                                                    'traceback': traceback.format_exc()})
        log('STATUS = JOINT_JPEG_FAILED |', error)
        raise


if __name__ == '__main__':
    main()
