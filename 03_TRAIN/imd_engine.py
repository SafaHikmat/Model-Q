"""IMD2020 training engine - the CASIA native RGB+SRM recipe (stage47/48 ResNet18, stage55 ResNet34).

What is copied UNCHANGED from CASIA (files in casia_recipe/, SHA256 checked at start):
  model (ResNet18+SRM, U-Net decoder, masked detection head), loss/optimizer (recipe46.py),
  metrics/threshold/schedule/loader helpers (f1_tools_512.py).
What is re-written here line-for-line from CASIA native_inputs45 / native46_inputs / native47_engine
(only the dataset access changes):
  uniform 512 crop per image per epoch, centered black padding + valid mask, dihedral augmentation,
  micro-batch 4 with weighted accumulation -> effective 8, AMP fp16, grad clip 1.0, EMA,
  warmup 1 epoch + cosine floor 0.01, native Validation tiling 512 / stride 384 (mean logits, sigmoid after),
  detection = max tile logit, selection = best Validation macro F1 under Au pixel FP cap 1%.
Dataset access: images/masks read with the 02_DATA_CHECK rules (PIL, raw pixels -> RGB,
mask P->L, max over RGB channels, >127). Only Train/Validation files are allowed; Test is never read.
"""
from contextlib import closing
from pathlib import Path
import copy
import csv
import hashlib
import json
import math
import os
import random
import threading
import time
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
SIZE, STRIDE, MASK_THR = 512, 384, 127


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------ reports
class Logger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open('a', encoding='utf-8')

    def __call__(self, *args):
        line = ' '.join(str(a) for a in args)
        print(line, flush=True)
        self.stream.write(line + '\n')
        self.stream.flush()


def atomic_json(path, value):
    path = Path(path); tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def atomic_csv(path, rows):
    path = Path(path); tmp = path.with_name(path.name + '.tmp')
    require(bool(rows), 'Empty CSV report')
    with tmp.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    os.replace(tmp, path)


def atomic_torch(path, value, torch):
    path = Path(path); tmp = path.with_name(path.name + '.tmp')
    torch.save(value, tmp); os.replace(tmp, path)


def atomic_npz(path, arrays):
    path = Path(path); tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(tmp, path)


# ------------------------------------------------------------------ split + read guard
def load_split(split_dir):
    """Verify the frozen SPLIT.py CSVs and return Train/Validation rows only."""
    split_dir = Path(split_dir)
    summary = json.loads((split_dir / 'split_summary.json').read_text(encoding='utf-8'))
    for k in ('train', 'val', 'test'):
        require(sha256(split_dir / f'{k}.csv') == summary['splits'][k]['sha256'],
                f'{k}.csv changed after SPLIT.py (SHA256 mismatch)')
    rows = {}
    for k in ('train', 'val'):                      # test.csv is hash-checked but never parsed here
        with (split_dir / f'{k}.csv').open(encoding='utf-8-sig', newline='') as stream:
            rows[k] = [dict(r, label=int(r['label']), width=int(r['width']), height=int(r['height']))
                       for r in csv.DictReader(stream)]
        require(all(r['split'] == k for r in rows[k]), 'Wrong split label inside ' + k)
        require(len(rows[k]) == summary['splits'][k]['images'], 'Row count differs from split summary: ' + k)
    return Path(summary['dataset_root']), rows, summary


class ReadGuard:
    """Only Train/Validation image and mask files may be opened."""
    def __init__(self, root, rows):
        self.root = Path(root).resolve(); self.lock = threading.Lock()
        self.allowed = {}
        for split, items in rows.items():
            for r in items:
                self.allowed[(self.root / r['image']).resolve()] = split
                if r['mask']:
                    self.allowed[(self.root / r['mask']).resolve()] = split
        self.counts = {'train': 0, 'val': 0}; self.blocked = []

    def path(self, relative):
        p = (self.root / relative).resolve()
        with self.lock:
            if p not in self.allowed:
                self.blocked.append(str(p)); raise RuntimeError('Blocked read outside Train/Validation: ' + str(p))
            self.counts[self.allowed[p]] += 1
        return p

    def summary(self):
        with self.lock:
            return {'train_file_reads': self.counts['train'], 'validation_file_reads': self.counts['val'],
                    'test_file_reads': 0, 'blocked_attempts': len(self.blocked)}


# ------------------------------------------------------------------ reading rules (identical to 02_DATA_CHECK)
def load_image(path):
    with Image.open(path) as im:
        return np.ascontiguousarray(np.asarray(im.convert('RGB')), dtype=np.uint8)


def load_mask(path):
    with Image.open(path) as im:
        if im.mode == 'P':
            im = im.convert('L')
        a = np.asarray(im)
    if a.ndim == 3:
        a = a[..., :3].max(axis=2)
    return np.where(a > MASK_THR, 255, 0).astype(np.uint8)


def load_pair(row, guard):
    rgb = load_image(guard.path(row['image']))
    h, w = rgb.shape[:2]
    require((w, h) == (row['width'], row['height']), 'Image size differs from split CSV: ' + row['image'])
    if row['label'] == 1:
        mask = load_mask(guard.path(row['mask']))
        require(mask.shape == (h, w) and mask.any(), 'Invalid mask: ' + row['mask'])
    else:
        mask = np.zeros((h, w), np.uint8)
    return rgb, mask


# ------------------------------------------------------------------ geometry (same code as CASIA native_inputs45)
def starts(length, size=SIZE, stride=STRIDE):
    require(type(length) is int and length > 0, 'Invalid tiling dimensions')
    if length <= size:
        return [0]
    out = list(range(0, length - size + 1, stride))
    if out[-1] != length - size:
        out.append(length - size)
    return out


def boxes(width, height):
    return [(x, y, min(width, SIZE), min(height, SIZE)) for y in starts(height) for x in starts(width)]


def crop_box(width, height, name, epoch, seed):
    token = hashlib.sha256(f'native45:{seed}:{epoch}:{name}'.encode('utf-8')).digest()
    rng = random.Random(int.from_bytes(token, 'big'))
    return rng.randint(0, max(width - SIZE, 0)), rng.randint(0, max(height - SIZE, 0)), min(width, SIZE), min(height, SIZE)


def make_patch(image, binary, box):
    x, y, w, h = box
    require(0 < w <= SIZE and 0 < h <= SIZE and 0 <= x <= image.shape[1] - w and 0 <= y <= image.shape[0] - h,
            'Crop box leaves image')
    top, left = (SIZE - h) // 2, (SIZE - w) // 2
    patch = np.zeros((SIZE, SIZE, 3), np.uint8); mask = np.zeros((SIZE, SIZE), np.uint8)
    valid = np.zeros((SIZE, SIZE), np.uint8)
    patch[top:top + h, left:left + w] = image[y:y + h, x:x + w]
    mask[top:top + h, left:left + w] = binary[y:y + h, x:x + w]
    valid[top:top + h, left:left + w] = 1
    return patch, mask, valid


def stitch(width, height, grid, tile_values):
    total = np.zeros((height, width), np.float32); count = np.zeros((height, width), np.int32)
    for (x, y, w, h), values in zip(grid, tile_values):
        top, left = (SIZE - h) // 2, (SIZE - w) // 2
        total[y:y + h, x:x + w] += values[top:top + h, left:left + w]
        count[y:y + h, x:x + w] += 1
    require((count > 0).all(), 'Validation grid leaves uncovered pixels')
    return total / count.astype(np.float32)


def augment_arrays(patch, mask, valid, name, epoch, seed):
    token = hashlib.sha256(f'native46:{seed}:{epoch}:{name}'.encode()).digest()
    turns, flip = token[0] % 4, token[1] % 2
    result = []
    for array in (patch, mask, valid):
        value = np.rot90(array, turns, axes=(0, 1))
        if flip:
            value = np.flip(value, axis=1)
        result.append(np.ascontiguousarray(value))
    return (*result, turns, flip)


def stable_sigmoid(values):
    values = np.asarray(values, dtype=np.float32)
    require(np.isfinite(values).all(), 'Nonfinite logits')
    out = np.empty_like(values); positive = values >= 0
    out[positive] = 1 / (1 + np.exp(-values[positive]))
    e = np.exp(values[~positive]); out[~positive] = e / (1 + e)
    return out


# ------------------------------------------------------------------ datasets
class TrainSet:
    def __init__(self, rows, guard, seed):
        self.rows, self.guard, self.seed, self.epoch = rows, guard, seed, 1

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        rgb, binary = load_pair(row, self.guard)
        box = crop_box(row['width'], row['height'], row['image'], self.epoch, self.seed)
        patch, mask, valid = make_patch(rgb, binary, box)
        label = int(np.any((mask > 0) & (valid > 0)))
        patch, mask, valid, turns, flip = augment_arrays(patch, mask, valid, row['image'], self.epoch, self.seed)
        return {'image': patch, 'mask': mask, 'valid_mask': valid, 'label': label, 'parent_label': row['label'],
                'filename': row['image'], 'box': box, 'rotation90': turns, 'flip': flip}


class ValSet:
    def __init__(self, rows, guard):
        self.rows, self.guard = rows, guard

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        rgb, mask = load_pair(row, self.guard)
        return row, rgb, mask


def tensor_batch(items, torch, device):
    images = np.stack([x['image'].transpose(2, 0, 1) for x in items]).astype(np.float32) / 255
    masks = np.stack([x['mask'][None] for x in items]).astype(np.float32) / 255
    valids = np.stack([x['valid_mask'][None] for x in items]).astype(np.float32)
    labels = np.array([x['label'] for x in items], dtype=np.float32)
    return tuple(torch.from_numpy(a).to(device) for a in (images, masks, labels, valids))


def smoke_subset(rows, n_au, n_tp):
    """Fixed subset that includes the largest and smallest image of each class."""
    chosen = []
    for label, count in ((0, n_au), (1, n_tp)):
        pool = sorted((r for r in rows if r['label'] == label), key=lambda r: r['image'])
        big = max(pool, key=lambda r: r['width'] * r['height']); small = min(pool, key=lambda r: r['width'] * r['height'])
        picked = {big['image']: big, small['image']: small}
        for r in pool:
            if len(picked) >= count:
                break
            picked[r['image']] = r
        chosen += list(picked.values())[:count]
    return sorted(chosen, key=lambda r: r['image'])


# ------------------------------------------------------------------ training pieces (CASIA native47)
def accumulated_loss(parts, mn, mp, n, p, recipe):
    all_w, pos_w = mn / n, (mp / p if p else 0.0)
    return (recipe.W_BCE * parts['mask_bce'] + recipe.W_DETECTION * parts['detection_bce']) * all_w + \
        recipe.W_TVERSKY * parts['tversky'] * pos_w


class EMA:
    def __init__(self, model):
        self.steps = 0; self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def update(self, model, torch):
        self.steps += 1; decay = min(.999, (1 + self.steps) / (10 + self.steps))
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if k.startswith('srm_filter.') or not v.dtype.is_floating_point:
                    self.shadow[k].copy_(v)
                else:
                    self.shadow[k].mul_(decay).add_(v.detach(), alpha=1 - decay)


def setup_cuda(torch, seed):
    require(torch.cuda.is_available(), 'CUDA unavailable - use the same Python environment as CASIA training')
    device = torch.device('cuda:0'); torch.cuda.set_device(device); torch.cuda.init()
    torch.manual_seed(seed); torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    return device


def train_epoch(model, dataset, optimizer, base_rates, scaler, ema, params, device, epoch, cfg, folder,
                torch, recipe, tools, log):
    model.train(); dataset.epoch = epoch
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(cfg['seed'] * 1000 + epoch)).tolist()
    steps = math.ceil(len(dataset) / cfg['effective_batch'])
    ok = skipped = seen = positives = empty_tp = 0
    sums = {k: 0.0 for k in ('loss', 'mask_bce', 'tversky', 'detection_bce')}
    views = []; view_hash = hashlib.sha256(); started = time.perf_counter()
    iterator = tools.batch_iterator(dataset, order, cfg['effective_batch'], lambda v: v, cfg['threads'], cfg['prefetch'])
    with closing(iterator):
        for number in range(1, steps + 1):
            group = next(iterator); n = len(group); p = sum(x['label'] for x in group)
            positives += p; empty_tp += sum(x['parent_label'] == 1 and x['label'] == 0 for x in group)
            for x in group:
                rec = {'epoch': epoch, 'filename': x['filename'], 'parent_label': x['parent_label'], 'patch_label': x['label'],
                       'box': list(x['box']), 'rotation90': int(x['rotation90']), 'flip': int(x['flip']),
                       'GT_positive_pixels': int(np.count_nonzero(x['mask'])), 'valid_pixels': int(x['valid_mask'].sum())}
                views.append(rec); view_hash.update(json.dumps(rec, sort_keys=True, separators=(',', ':')).encode())
            factor = tools.lr_factor((epoch - 1) * steps + number - 1, steps, cfg['epochs'] * steps, .01, 'cosine')
            tools.set_learning_rates(optimizer, base_rates, factor); optimizer.zero_grad(set_to_none=True)
            part_sums = {k: 0.0 for k in sums}
            for s in range(0, n, cfg['micro_batch']):
                micro = group[s:s + cfg['micro_batch']]; mn = len(micro); mp = sum(x['label'] for x in micro)
                image, mask, label, valid = tensor_batch(micro, torch, device)
                with torch.autocast('cuda', dtype=torch.float16):
                    out = model(image, valid)
                _, parts = recipe.compute_loss(out, mask, label, valid)
                loss = accumulated_loss(parts, mn, mp, n, p, recipe)
                require(bool(torch.isfinite(loss)), 'Nonfinite accumulated loss')
                scaler.scale(loss).backward()
                part_sums['loss'] += float(loss.detach())
                for k in ('mask_bce', 'detection_bce'):
                    part_sums[k] += float(parts[k].detach()) * mn / n
                part_sums['tversky'] += float(parts['tversky'].detach()) * (mp / p if p else 0)
                del image, mask, label, valid, out, loss, parts
            scaler.unscale_(optimizer)
            if all(q.grad is None or bool(torch.isfinite(q.grad).all()) for q in params):
                require(bool(torch.isfinite(torch.nn.utils.clip_grad_norm_(params, 1.0))), 'Nonfinite gradient norm')
            before = float(scaler.get_scale()); scaler.step(optimizer); scaler.update()
            if float(scaler.get_scale()) >= before:
                ok += 1; ema.update(model, torch)
            else:
                skipped += 1
            seen += n
            for k in sums:
                sums[k] += part_sums[k] * n
            if number == 1 or number % 50 == 0 or number == steps:
                el = time.perf_counter() - started
                log(f"  {cfg['run_name']} epoch {epoch}/{cfg['epochs']}: update {number}/{steps}, "
                    f"loss={sums['loss'] / seen:.4f}, {el / 60:.1f} min, ETA {(steps - number) * el / number / 60:.1f} min")
    require(seen == len(dataset) and ok > 0, 'Incomplete epoch or all AMP steps skipped')
    atomic_csv(folder / 'train_views' / f'epoch{epoch:03d}.csv', views)
    return {**{k: v / seen for k, v in sums.items()}, 'optimizer_updates': ok, 'amp_skipped_steps': skipped,
            'positive_crops': positives, 'negative_crops': seen - positives, 'Tp_parent_crops_without_GT': empty_tp,
            'train_views_sha256': view_hash.hexdigest(), 'train_seconds': time.perf_counter() - started}


def infer_native(model, rgb, binary, batch_size, device, torch):
    h, w = binary.shape; grid = boxes(w, h); tile_logits = []; det = []
    for s in range(0, len(grid), batch_size):
        tuples = [make_patch(rgb, binary, b) for b in grid[s:s + batch_size]]
        x = torch.from_numpy(np.stack([p.transpose(2, 0, 1) for p, _, _ in tuples]).astype(np.float32) / 255).to(device)
        v = torch.from_numpy(np.stack([q[None] for _, _, q in tuples]).astype(np.float32)).to(device)
        with torch.no_grad():
            out = model(x, v)
        values = out['mask_logits'][:, 0].float().cpu().numpy(); scores = out['detection_logits'].float().cpu().numpy()
        require(np.isfinite(values).all() and np.isfinite(scores).all(), 'Nonfinite inference')
        tile_logits.extend(values); det.extend(scores.tolist())
    stitched = stitch(w, h, grid, tile_logits)
    return stitched, float(stable_sigmoid(np.array(max(det)))), len(grid)


def validate(model, dataset, device, cfg, torch, tools, log):
    model.eval(); names = []; labels = []; pos = []; neg = []; det = []; aps = []; tiles = []; per_image = []
    started = time.perf_counter()
    iterator = tools.batch_iterator(dataset, range(len(dataset)), 1, lambda v: v[0], cfg['threads'], cfg['prefetch'])
    with closing(iterator):
        for i in range(len(dataset)):
            row, rgb, binary = next(iterator)
            logits, score, n_tiles = infer_native(model, rgb, binary, cfg['micro_batch'], device, torch)
            prob = stable_sigmoid(logits); gt = binary > 0
            ph, nh = tools.histograms_for_image(prob, np.ones_like(gt), gt)
            names.append(row['image']); labels.append(row['label']); pos.append(ph); neg.append(nh)
            det.append(score); tiles.append(n_tiles)
            if row['label'] == 1:
                aps.append(tools.exact_average_precision(logits.ravel(), gt.ravel()))
            per_image.append({'image': row['image'], 'label': row['label'], 'width': row['width'],
                              'height': row['height'], 'tiles': n_tiles, 'gt_pixels': int(gt.sum()),
                              'detection_probability': score})
            if (i + 1) % 50 == 0 or i + 1 == len(dataset):
                log(f"  Validation {cfg['run_name']}: {i + 1}/{len(dataset)}")
    arrays = {'filenames': np.asarray(names), 'labels': np.asarray(labels, np.int8),
              'pos_hist': np.stack(pos).astype(np.int64), 'neg_hist': np.stack(neg).astype(np.int64),
              'detection_probability': np.asarray(det, np.float32), 'tile_count': np.asarray(tiles, np.int16)}
    summary = tools.validation_summary(arrays['pos_hist'], arrays['neg_hist'], arrays['labels'],
                                       arrays['detection_probability'], au_fp_cap=.01, exact_macro_ap=float(np.mean(aps)))
    return summary, arrays, per_image, time.perf_counter() - started


def cpu_state(state):
    return {k: v.detach().cpu().clone() for k, v in state.items()}


# ------------------------------------------------------------------ one model run
def run(report_dir, ckpt_dir, cfg, build_model, train_rows, val_rows, guard, torch, recipe, tools, log, resume):
    device = setup_cuda(torch, cfg['seed'])
    train = TrainSet(train_rows, guard, cfg['seed']); validation = ValSet(val_rows, guard)
    torch.manual_seed(cfg['seed']); torch.cuda.reset_peak_memory_stats(device)
    model = build_model(device)
    optimizer, base_rates, params = recipe.build_optimizer(model)
    scaler = torch.amp.GradScaler('cuda', enabled=True); ema = EMA(model)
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
    atomic_json(report_dir / 'config.json', cfg)
    (report_dir / 'train_views').mkdir(exist_ok=True)
    log(f"RUN {cfg['run_name']} | Train {len(train)} | Validation {len(validation)} | micro {cfg['micro_batch']} "
        f"| effective {cfg['effective_batch']} | updates/epoch {math.ceil(len(train) / cfg['effective_batch'])}")
    for epoch in (() if stopped else range(start, cfg['epochs'] + 1)):
        t0 = time.perf_counter()
        stats = train_epoch(model, train, optimizer, base_rates, scaler, ema, params, device, epoch, cfg,
                            report_dir, torch, recipe, tools, log)
        state = model.state_dict()
        for k, v in frozen_ref.items():
            require(torch.equal(state[k].detach().cpu(), v), 'Fixed SRM filter or frozen encoder BN changed: ' + k)
        evaluation.load_state_dict(ema.shadow, strict=True)
        result, arrays, per_image, val_seconds = validate(evaluation, validation, device, cfg, torch, tools, log)
        eligible, score = tools.epoch_selection(result, 'macro_f1_constrained')
        improved = (eligible or cfg['smoke']) and (best is None or score > best['score'] + 1e-6)
        if improved:
            best = {'epoch': epoch, 'score': score, 'model_state_dict': cpu_state(ema.shadow), 'summary': result}
            bad = 0
            atomic_torch(ckpt_dir / 'best_checkpoint.pt', {'purpose': 'IMD2020_NATIVE_BEST_EMA', 'run': cfg['run_name'],
                         'epoch': epoch, 'model_state_dict': best['model_state_dict'], 'validation': result,
                         'config': cfg}, torch)
            atomic_npz(report_dir / 'best_validation_histograms.npz', arrays)
            atomic_csv(report_dir / 'best_validation_per_image.csv', per_image)
        else:
            bad += 1
        stopped = ('early_stopping_patience' if not cfg['smoke'] and epoch >= cfg['min_epochs'] and bad >= cfg['patience']
                   else 'epoch_limit' if epoch == cfg['epochs'] else '')
        history.append({'epoch': epoch, 'train_loss': stats['loss'], 'mask_bce': stats['mask_bce'],
                        'tversky': stats['tversky'], 'detection_bce': stats['detection_bce'],
                        'positive_crops': stats['positive_crops'], 'negative_crops': stats['negative_crops'],
                        'Tp_parent_crops_without_GT': stats['Tp_parent_crops_without_GT'],
                        'amp_skipped_steps': stats['amp_skipped_steps'], 'train_views_sha256': stats['train_views_sha256'],
                        'val_macro_f1_constrained': score, 'val_threshold': result['threshold_constrained'],
                        'val_constraint_met': result['constraint_met'], 'val_au_pixel_fp': result['au_pixel_fp_rate_constrained'],
                        'val_macro_f1_fixed0.5': result['macro_f1_fixed'], 'val_macro_ap': result['macro_ap'],
                        'val_detection_auc': result['detection_auc'], 'train_seconds': stats['train_seconds'],
                        'val_seconds': val_seconds, 'epoch_seconds': time.perf_counter() - t0, 'is_best': improved})
        atomic_torch(last_file, {'epoch': epoch, 'model_state_dict': model.state_dict(),
                     'optimizer_state_dict': optimizer.state_dict(), 'scaler_state_dict': scaler.state_dict(),
                     'ema_state': ema.shadow, 'ema_steps': ema.steps, 'history': history, 'best': best,
                     'bad_epochs': bad, 'rng_state': torch.get_rng_state(), 'cuda_rng_state': torch.cuda.get_rng_state(),
                     'config': cfg, 'stop_reason': stopped}, torch)
        atomic_csv(report_dir / 'history.csv', history)
        log(f"EPOCH {epoch} | macro F1={score:.4f} (thr={result['threshold_constrained']:.3f}, "
            f"Au FP={result['au_pixel_fp_rate_constrained']:.4f}) | F1@0.5={result['macro_f1_fixed']:.4f} | "
            f"AP={result['macro_ap']:.4f} | AUC={result['detection_auc']:.4f} | "
            f"{(time.perf_counter() - t0) / 60:.1f} min | {'BEST' if improved else 'no gain'}")
        if stopped:
            break

    require(best is not None, 'No epoch met the Au pixel FP cap; do not relax the cap')
    saved = torch.load(ckpt_dir / 'best_checkpoint.pt', map_location='cpu', weights_only=True)
    require(saved['epoch'] == best['epoch'], 'Saved best checkpoint does not match')
    evaluation.load_state_dict(saved['model_state_dict'], strict=True); del saved
    reloaded, _, _, _ = validate(evaluation, validation, device, cfg, torch, tools, log)
    require(all(abs(reloaded[k] - best['summary'][k]) <= 1e-5 for k in
                ('macro_f1_constrained', 'macro_f1_fixed', 'macro_ap', 'detection_auc')), 'Reloaded best metrics differ')
    gs = guard.summary()
    require(gs['blocked_attempts'] == 0, 'A read outside Train/Validation was attempted')
    policy = {'valid': bool(reloaded['constraint_met']) and not cfg['smoke'], 'smoke_only': cfg['smoke'],
              'checkpoint': str(ckpt_dir / 'best_checkpoint.pt'), 'checkpoint_sha256': sha256(ckpt_dir / 'best_checkpoint.pt'),
              'epoch': best['epoch'], 'uses_ema_weights': True, 'uses_TTA': False,
              'threshold_single_model': reloaded['threshold_constrained'], 'au_fp_cap': .01,
              'note': 'single-model threshold for reference only; the ensemble threshold is chosen later on Validation'}
    atomic_json(report_dir / 'freeze_policy.json', policy)
    summary = {'status': 'IMD_SMOKE_PASSED' if cfg['smoke'] else 'IMD_FULL_PASSED', 'run': cfg['run_name'],
               'stop_reason': stopped, 'best_epoch': best['epoch'], 'validation': reloaded, 'freeze_policy': policy,
               'read_guard': gs, 'test_evaluated': False, 'checkpoint_reload_checked': True,
               'peak_cuda_allocated_mib': torch.cuda.max_memory_allocated(device) / 2 ** 20}
    atomic_json(report_dir / 'summary.json', summary)
    old_failure = report_dir / 'failure.json'
    if old_failure.exists():                      # an interruption that was resumed successfully
        os.replace(old_failure, report_dir / 'failure_before_resume.json')
    return summary
