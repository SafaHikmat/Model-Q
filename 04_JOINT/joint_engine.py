"""Joint CASIA v2 + IMD2020 training engine (pilot: one model).

Everything that defines the recipe comes UNCHANGED from 03_TRAIN (imd_engine.py + casia_recipe/):
model, loss, optimizer, schedule, AMP, EMA, crops, augmentation, native validation, metrics.
Only the data changes: Train = CASIA v2 Train + IMD2020 Train (plain union, each image once per epoch).

Data access:
  CASIA  : exactly as the CASIA native training (native_inputs45.load_inventory on the frozen v2
           manifests, SHA256 of every file checked before decoding, cv2 decode, BGR->RGB, binary GT).
  IMD2020: exactly as 03_TRAIN (frozen SPLIT.py CSVs, PIL rules of 02_DATA_CHECK).
  Test rows of both datasets never enter the read allowlist.
Validation: CASIA Validation and IMD2020 Validation are evaluated separately, each with its own
threshold chosen on its own Validation (Au pixel FP cap 1%).
Selection: mean of the two constrained macro F1 values; an epoch is eligible only if BOTH caps are met.
"""
from contextlib import closing
from pathlib import Path
import copy
import hashlib
import math
import threading
import time
import numpy as np

import imd_engine as E

require = E.require


# ------------------------------------------------------------------ CASIA rows (frozen v2 manifests)
def load_casia(native, original_root, geometry_csv):
    root = Path(original_root)
    rows, counts = native.load_inventory(native.read_csv(root / 'split_manifest.csv'),
                                         native.read_csv(root / 'materialized_manifest_original.csv'),
                                         native.read_csv(geometry_csv),
                                         native.read_csv(root / 'reports' / 'file_checksums.csv'))
    out = {'train': [], 'val': []}
    for r in rows:
        require(r['split'] in ('train', 'validation'), 'Test row returned by CASIA inventory')
        split = 'train' if r['split'] == 'train' else 'val'
        out[split].append({'dataset': 'CASIA', 'split': split, 'group': r['filename'],
                           'label': int(r['class'] == 'Tp'), 'image': 'CASIA/' + r['image_path'],
                           'mask': ('CASIA/' + r['mask_path']) if r['mask_path'] else '',
                           'width': r['original_width'], 'height': r['original_height'],
                           'tamper_type': r['tamper_type'], '_casia': r})
    return out, counts


def tag_imd(rows):
    return {k: [dict(r, dataset='IMD2020', tamper_type='Tampered' if r['label'] else 'Authentic') for r in v]
            for k, v in rows.items()}


class JointReader:
    """One read gate for both datasets. Only Train/Validation files can be opened."""
    def __init__(self, native, casia_root, imd_root, casia_rows, imd_rows, cv2):
        self.native, self.casia_root, self.cv2 = native, Path(casia_root), cv2
        self.imd_guard = E.ReadGuard(imd_root, imd_rows)
        self.allowed = {}
        for split, items in casia_rows.items():
            for r in items:
                c = r['_casia']
                self.allowed[native.safe_path(self.casia_root, c['image_path'])] = (split, c['_image_sha256'])
                if c['mask_path']:
                    self.allowed[native.safe_path(self.casia_root, c['mask_path'])] = (split, c['_mask_sha256'])
        self.lock = threading.Lock(); self.casia_counts = {'train': 0, 'val': 0}; self.blocked = []

    def _casia_decode(self, relative, flag):
        path = self.native.safe_path(self.casia_root, relative)
        with self.lock:
            if path not in self.allowed:
                self.blocked.append(str(path)); raise RuntimeError('Blocked CASIA read: ' + str(path))
            split, digest = self.allowed[path]; self.casia_counts[split] += 1
        blob = path.read_bytes()
        require(hashlib.sha256(blob).hexdigest() == digest, 'CASIA bytes changed since materialization: ' + str(path))
        array = self.cv2.imdecode(np.frombuffer(blob, np.uint8), flag)
        require(array is not None and array.dtype == np.uint8, 'Cannot decode CASIA file: ' + str(path))
        return array

    def load(self, row):
        if row['dataset'] == 'IMD2020':
            return E.load_pair(row, self.imd_guard)
        c = row['_casia']; h, w = row['height'], row['width']
        image = self._casia_decode(c['image_path'], self.cv2.IMREAD_COLOR)
        require(image.shape == (h, w, 3), 'CASIA native dimensions changed: ' + c['filename'])
        mask = np.zeros((h, w), np.uint8)
        if c['mask_path']:
            mask = self._casia_decode(c['mask_path'], self.cv2.IMREAD_UNCHANGED)
            require(mask.shape == (h, w) and np.isin(mask, (0, 255)).all() and mask.any(), 'Invalid CASIA GT')
        return np.ascontiguousarray(image[:, :, ::-1]), mask

    def summary(self):
        g = self.imd_guard.summary()
        with self.lock:
            return {'CASIA_train_reads': self.casia_counts['train'], 'CASIA_validation_reads': self.casia_counts['val'],
                    'IMD_train_reads': g['train_file_reads'], 'IMD_validation_reads': g['validation_file_reads'],
                    'test_file_reads': 0, 'blocked_attempts': len(self.blocked) + g['blocked_attempts']}


# ------------------------------------------------------------------ datasets (same views as 03_TRAIN)
class TrainSet:
    def __init__(self, rows, reader, seed):
        self.rows, self.reader, self.seed, self.epoch = rows, reader, seed, 1

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        rgb, binary = self.reader.load(row)
        box = E.crop_box(row['width'], row['height'], row['image'], self.epoch, self.seed)
        patch, mask, valid = E.make_patch(rgb, binary, box)
        label = int(np.any((mask > 0) & (valid > 0)))
        patch, mask, valid, turns, flip = E.augment_arrays(patch, mask, valid, row['image'], self.epoch, self.seed)
        return {'image': patch, 'mask': mask, 'valid_mask': valid, 'label': label, 'parent_label': row['label'],
                'filename': row['image'], 'box': box, 'rotation90': turns, 'flip': flip}


class ValSet:
    def __init__(self, rows, reader):
        self.rows, self.reader = rows, reader

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        rgb, mask = self.reader.load(row)
        return row, rgb, mask


def smoke_subset(rows, n_au, n_tp):
    return E.smoke_subset(rows, n_au, n_tp)


# ------------------------------------------------------------------ one joint run
KEYS = ('macro_f1_constrained', 'macro_f1_fixed', 'macro_ap', 'detection_auc')


def run(report_dir, ckpt_dir, cfg, build_model, train_rows, val_sets, reader, torch, recipe, tools, log, resume):
    """val_sets = {'CASIA': rows, 'IMD2020': rows}"""
    device = E.setup_cuda(torch, cfg['seed'])
    train = TrainSet(train_rows, reader, cfg['seed'])
    validations = {name: ValSet(rows, reader) for name, rows in val_sets.items()}
    torch.manual_seed(cfg['seed']); torch.cuda.reset_peak_memory_stats(device)
    model = build_model(device)
    optimizer, base_rates, params = recipe.build_optimizer(model)
    scaler = torch.amp.GradScaler('cuda', enabled=True); ema = E.EMA(model)
    evaluation = copy.deepcopy(model).eval()
    frozen_ref = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                  if k.startswith('srm_filter.') or 'running_' in k}
    history, best, bad, start, stopped = [], None, 0, 1, ''
    last_file = ckpt_dir / 'last.pt'
    if resume:
        require(last_file.is_file(), 'Nothing to resume: last.pt not found in ' + str(ckpt_dir))
        last = torch.load(last_file, map_location='cpu', weights_only=True)
        same = {k: v for k, v in last['config'].items() if k != 'smoke_reference'} == \
            {k: v for k, v in cfg.items() if k != 'smoke_reference'}
        require(same, 'Settings or code changed since the interrupted run; keep them identical')
        cfg = last['config']
        model.load_state_dict(last['model_state_dict'], strict=True); optimizer.load_state_dict(last['optimizer_state_dict'])
        scaler.load_state_dict(last['scaler_state_dict']); ema.steps = last['ema_steps']
        ema.shadow = {k: v.to(device) for k, v in last['ema_state'].items()}
        torch.set_rng_state(last['rng_state']); torch.cuda.set_rng_state(last['cuda_rng_state'])
        history, best, bad, start, stopped = last['history'], last['best'], last['bad_epochs'], last['epoch'] + 1, last['stop_reason']
        log(f'Resumed after epoch {last["epoch"]}'); del last
    E.atomic_json(report_dir / 'config.json', cfg)
    (report_dir / 'train_views').mkdir(exist_ok=True)
    log(f"RUN {cfg['run_name']} | Train {len(train)} (CASIA {cfg['train_CASIA']} + IMD {cfg['train_IMD']}) | "
        f"Validation CASIA {len(validations['CASIA'])} + IMD {len(validations['IMD2020'])} | "
        f"updates/epoch {math.ceil(len(train) / cfg['effective_batch'])}")
    for epoch in (() if stopped else range(start, cfg['epochs'] + 1)):
        t0 = time.perf_counter()
        stats = E.train_epoch(model, train, optimizer, base_rates, scaler, ema, params, device, epoch, cfg,
                              report_dir, torch, recipe, tools, log)
        state = model.state_dict()
        for k, v in frozen_ref.items():
            require(torch.equal(state[k].detach().cpu(), v), 'Fixed SRM filter or frozen encoder BN changed: ' + k)
        evaluation.load_state_dict(ema.shadow, strict=True)
        results, arrays, per_image = {}, {}, {}
        for name, dataset in validations.items():
            local = dict(cfg, run_name=f"{cfg['run_name']} {name}")
            results[name], arrays[name], per_image[name], _ = E.validate(evaluation, dataset, device, local, torch, tools, log)
        eligible = all(tools.epoch_selection(results[n], 'macro_f1_constrained')[0] for n in results)
        score = float(np.mean([results[n]['macro_f1_constrained'] for n in results]))
        improved = (eligible or cfg['smoke']) and (best is None or score > best['score'] + 1e-6)
        if improved:
            best = {'epoch': epoch, 'score': score, 'summaries': results}
            bad = 0
            E.atomic_torch(ckpt_dir / 'best_checkpoint.pt', {'purpose': 'JOINT_CASIA_IMD_NATIVE_BEST_EMA',
                           'run': cfg['run_name'], 'epoch': epoch, 'model_state_dict': E.cpu_state(ema.shadow),
                           'validation': results, 'config': cfg}, torch)
            for n in results:
                E.atomic_npz(report_dir / f'best_validation_histograms_{n}.npz', arrays[n])
                E.atomic_csv(report_dir / f'best_validation_per_image_{n}.csv', per_image[n])
        else:
            bad += 1
        stopped = ('early_stopping_patience' if not cfg['smoke'] and epoch >= cfg['min_epochs'] and bad >= cfg['patience']
                   else 'epoch_limit' if epoch == cfg['epochs'] else '')
        rec = {'epoch': epoch, 'train_loss': stats['loss'], 'mask_bce': stats['mask_bce'], 'tversky': stats['tversky'],
               'detection_bce': stats['detection_bce'], 'positive_crops': stats['positive_crops'],
               'negative_crops': stats['negative_crops'], 'amp_skipped_steps': stats['amp_skipped_steps'],
               'train_views_sha256': stats['train_views_sha256'], 'selection_score_mean_f1': score, 'eligible': eligible}
        for n, r in results.items():
            rec.update({f'{n}_macro_f1_constrained': r['macro_f1_constrained'], f'{n}_threshold': r['threshold_constrained'],
                        f'{n}_constraint_met': r['constraint_met'], f'{n}_au_pixel_fp': r['au_pixel_fp_rate_constrained'],
                        f'{n}_macro_f1_fixed0.5': r['macro_f1_fixed'], f'{n}_macro_ap': r['macro_ap'],
                        f'{n}_detection_auc': r['detection_auc']})
        rec.update({'train_seconds': stats['train_seconds'], 'epoch_seconds': time.perf_counter() - t0, 'is_best': improved})
        history.append(rec)
        E.atomic_torch(last_file, {'epoch': epoch, 'model_state_dict': model.state_dict(),
                       'optimizer_state_dict': optimizer.state_dict(), 'scaler_state_dict': scaler.state_dict(),
                       'ema_state': ema.shadow, 'ema_steps': ema.steps, 'history': history, 'best': best,
                       'bad_epochs': bad, 'rng_state': torch.get_rng_state(), 'cuda_rng_state': torch.cuda.get_rng_state(),
                       'config': cfg, 'stop_reason': stopped}, torch)
        E.atomic_csv(report_dir / 'history.csv', history)
        c, m = results['CASIA'], results['IMD2020']
        log(f"EPOCH {epoch} | CASIA F1={c['macro_f1_constrained']:.4f} (thr {c['threshold_constrained']:.3f}) "
            f"AP={c['macro_ap']:.4f} AUC={c['detection_auc']:.4f} | IMD F1={m['macro_f1_constrained']:.4f} "
            f"(thr {m['threshold_constrained']:.3f}) AP={m['macro_ap']:.4f} AUC={m['detection_auc']:.4f} | "
            f"mean {score:.4f} | {(time.perf_counter() - t0) / 60:.1f} min | {'BEST' if improved else 'no gain'}")
        if stopped:
            break

    require(best is not None, 'No epoch met both Au pixel FP caps; do not relax the cap')
    saved = torch.load(ckpt_dir / 'best_checkpoint.pt', map_location='cpu', weights_only=True)
    require(saved['epoch'] == best['epoch'], 'Saved best checkpoint does not match')
    evaluation.load_state_dict(saved['model_state_dict'], strict=True); del saved
    reloaded = {}
    for name, dataset in validations.items():
        reloaded[name], _, _, _ = E.validate(evaluation, dataset, device, dict(cfg, run_name=name), torch, tools, log)
        require(all(abs(reloaded[name][k] - best['summaries'][name][k]) <= 1e-5 for k in KEYS),
                'Reloaded best metrics differ: ' + name)
    rs = reader.summary()
    require(rs['blocked_attempts'] == 0, 'A read outside Train/Validation was attempted')
    policy = {'valid': all(r['constraint_met'] for r in reloaded.values()) and not cfg['smoke'], 'smoke_only': cfg['smoke'],
              'checkpoint': str(ckpt_dir / 'best_checkpoint.pt'), 'checkpoint_sha256': E.sha256(ckpt_dir / 'best_checkpoint.pt'),
              'epoch': best['epoch'], 'uses_ema_weights': True, 'uses_TTA': False,
              'thresholds_single_model': {n: r['threshold_constrained'] for n, r in reloaded.items()}, 'au_fp_cap': .01}
    E.atomic_json(report_dir / 'freeze_policy.json', policy)
    summary = {'status': 'JOINT_SMOKE_PASSED' if cfg['smoke'] else 'JOINT_FULL_PASSED', 'run': cfg['run_name'],
               'stop_reason': stopped, 'best_epoch': best['epoch'], 'selection_score_mean_f1': best['score'],
               'validation': reloaded, 'freeze_policy': policy, 'read_guard': rs, 'test_evaluated': False,
               'checkpoint_reload_checked': True, 'peak_cuda_allocated_mib': torch.cuda.max_memory_allocated(device) / 2 ** 20}
    E.atomic_json(report_dir / 'summary.json', summary)
    return summary
