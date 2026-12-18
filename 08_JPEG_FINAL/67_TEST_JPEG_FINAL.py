"""Stage67 (stage B) - ONE-TIME Test of the final model: joint training (CASIA v2 + IMD2020) + JPEG augmentation,
ensemble C_all6_flip4 (3 x ResNet18 + 3 x ResNet34, 4 flips). Run in Python IDLE with F5.
Approved by the supervisor on 2026-11-19 as the main model (the old CASIA-only model stays as the baseline).

Everything is frozen BEFORE this program: models, ensemble and all thresholds come from stage66
(08_JPEG_FINAL\\reports\\ens66_VALIDATION_*\\frozen_choice_JPEG.json, chosen on Validation only). Nothing is chosen here.

Parts (each FULL part runs once; a part that already passed is skipped, so after a crash just press F5 again):
  v2_test       CASIA v2 Test (906 Tp + 1507 Au), CASIA thresholds                         ~1 h
  imd_test      IMD2020 Test (398 Tp + 82 Au), IMD2020 thresholds                         ~1 h
  v1            CASIA v1 (920 Tp + 800 Au, never used for training), CASIA thresholds      ~0.5 h
  v2_test_jpeg  CASIA v2 Test re-compressed in memory at JPEG 95/85/75/65 (as stage63), CASIA thresholds   ~3.5 h
Reported for every part (predeclared): pixel macro F1 at the frozen primary threshold (main number) and at 0.5,
pooled F1 (all tampered pixels together, as IMDL-BenCo) at both, pixel AP, block32 F1, zero-overlap images,
Au pixel FP, detection AUC, detection accuracy / balanced accuracy / Au flagged at the frozen detection threshold
and at 0.5, 95% bootstrap CI of the macro F1 (IMD2020: clustered by original-photo folder), and per tamper type.
Order: MODE = 'SMOKE' (~10 min, a few images per part, writes nothing that counts) -> MODE = 'FULL' (~6 h, overnight).
Put this file in   C:\\Users\\ASUS\\OneDrive\\Pictures\\IMD2020بري فاينل\\08_JPEG_FINAL\\67_TEST_JPEG_FINAL.py
Run it ONLY when nothing else uses the GPU.
"""
from collections import Counter
from datetime import datetime
from pathlib import Path
import csv
import gc
import importlib.util
import json
import sys
import time
import traceback
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
TRAIN03 = HERE.parent / '03_TRAIN'
JPEG05 = HERE.parent / '05_JOINT_JPEG'
sys.path.insert(0, str(TRAIN03))

# ======================= SETTINGS
MODE = 'FULL'         # 'SMOKE' -> 'FULL'
PARTS = ('v2_test', 'imd_test', 'v1', 'v2_test_jpeg')
V1_ROOT = Path(r'C:\Users\ASUS\OneDrive\Pictures\CASIA v1بري فاينل')
BATCH = 4
# =======================

STAGE60 = V1_ROOT / '2-evaluation' / '60_casia_v1_cross_dataset.py'
STAGE63 = V1_ROOT / '5-jpeg' / '63_jpeg_sensitivity.py'
SEEDS = (2026, 2027, 2028)
FLIPS = ('id', 'h', 'v', 'hv')
QUALITIES = (95, 85, 75, 65)
BLOCK = 32
BOOTSTRAP = 2000
# old models, from their Test reports (for the side-by-side table only)
OLD = {'v2_test': {'model': 'CASIA-only ensemble (03_Test)', 'macro_f1_primary': 0.7980, 'macro_f1_0.5': 0.7809,
                   'macro_AP': 0.8968, 'block32_F1': 0.8448, 'detection_AUC': 0.9984, 'detection_accuracy_0.5': 0.9726},
       'imd_test': {'model': 'IMD2020-only ensemble (05_TEST)', 'macro_f1_primary': 0.564, 'macro_f1_0.5': 0.578,
                    'macro_AP': 0.700, 'block32_F1': 0.574, 'detection_AUC': 0.857, 'detection_balanced_accuracy_0.5': 0.654,
                    'Au_flagged_0.5': '53/82'},
       'v1': {'model': 'CASIA-only ensemble (stage60)', 'macro_f1_primary': 0.324, 'macro_f1_0.5': 0.320,
              'pooled_f1_0.5': 0.595, 'detection_AUC': 0.791}}

import imd_engine as E
import TRAIN_IMD as T03

require = E.require


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module; spec.loader.exec_module(module)
    return module


def read_json(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))


# ------------------------------------------------------------------ frozen choice from stage66
def frozen_choice():
    found = [f for f in (HERE / 'reports').glob('ens66_VALIDATION_*/frozen_choice_JPEG.json')]
    require(len(found) == 1, f'Expected exactly one stage66 frozen choice, found {len(found)}')
    summ = read_json(found[0].parent / 'summary.json')
    require(summ.get('status') == 'ENS66_VALIDATION_PASSED', 'Stage66 did not pass')
    choice = read_json(found[0])
    require(choice['config'] == 'C_all6_flip4' and len(choice['members']) == 24, 'Unexpected frozen config')
    return found[0], choice


def load_models(choice, torch, torchvision, nn, srm, log, device):
    makers = {}
    for e in ('r18', 'r34'):
        T03.MODEL = e
        make, _, count = T03.initial_state(torch, torchvision, nn, srm, log)
        makers[e] = (make, count)
    models = {}
    for key, info in choice['checkpoints'].items():
        e, s = key.split('_'); s = int(s)
        path = JPEG05 / 'checkpoints' / f'jointjpeg_{e}_seed{s}_FULL' / 'best_checkpoint.pt'
        require(E.sha256(path) == info['sha256'], 'Checkpoint differs from the frozen choice: ' + key)
        saved = torch.load(path, map_location='cpu', weights_only=True)
        require(saved.get('purpose') == 'JOINT_CASIA_IMD_NATIVE_BEST_EMA' and saved.get('epoch') == info['epoch'], 'Wrong checkpoint')
        model = makers[e][0](); model.load_state_dict(saved['model_state_dict'], strict=True); del saved
        require(sum(p.numel() for p in model.parameters()) == makers[e][1], 'Parameter count changed')
        models[(e, s)] = model.to(device).eval()
        log(f'Loaded jointjpeg_{e}_seed{s}_FULL | epoch {info["epoch"]} | SHA256 matches the frozen choice')
    return models


# ------------------------------------------------------------------ inference (as stage66)
def flip(a, kind):
    if kind == 'id': return a
    if kind == 'h': return np.ascontiguousarray(a[:, ::-1])
    if kind == 'v': return np.ascontiguousarray(a[::-1, :])
    return np.ascontiguousarray(a[::-1, ::-1])


def infer(model, rgb, device, torch):
    h, w = rgb.shape[:2]; grid = E.boxes(w, h); empty = np.zeros((h, w), np.uint8)
    tile_logits, det = [], []
    for start in range(0, len(grid), BATCH):
        tuples = [E.make_patch(rgb, empty, b) for b in grid[start:start + BATCH]]
        x = torch.from_numpy(np.stack([p.transpose(2, 0, 1) for p, _, _ in tuples]).astype(np.float32) / 255).to(device)
        v = torch.from_numpy(np.stack([q[None] for _, _, q in tuples]).astype(np.float32)).to(device)
        with torch.no_grad():
            out = model(x, v)
        values = out['mask_logits'][:, 0].float().cpu().numpy(); scores = out['detection_logits'].float().cpu().numpy()
        require(np.isfinite(values).all() and np.isfinite(scores).all(), 'Nonfinite inference')
        tile_logits.extend(values); det.extend(scores.tolist())
    return E.stitch(w, h, grid, tile_logits), float(max(det))


def ensemble(models, rgb, device, torch):
    total, det, n = None, 0.0, 0
    for key in sorted(models):
        for kind in FLIPS:
            lg, d = infer(models[key], flip(rgb, kind), device, torch)
            lg = flip(lg, kind)
            total = lg.astype(np.float64) if total is None else total + lg
            det += d; n += 1
    require(n == 24, 'Expected 24 passes')
    return (total / n).astype(np.float32), det / n


def block_stats(prob, truth, b=BLOCK):
    h, w = prob.shape; nh, nw = -(-h // b), -(-w // b)
    G = np.zeros((nh * b, nw * b), np.float32); G[:h, :w] = truth
    V = np.zeros((nh * b, nw * b), np.float32); V[:h, :w] = 1
    M = np.full((nh * b, nw * b), -1, np.float32); M[:h, :w] = prob
    r = lambda a: a.reshape(nh, b, nw, b)
    return r(M).max((1, 3)).ravel(), (r(G).sum((1, 3)) / r(V).sum((1, 3))).ravel()


class Collector:
    """Same quantities as the stage52/66 states: per-image pixel histograms, detection probability, exact AP, blocks."""
    def __init__(self, tools):
        self.tools = tools
        self.d = {k: [] for k in ('name', 'group', 'kind', 'labels', 'pos_hist', 'neg_hist', 'detection_probability', 'exact_pixel_AP')}
        self.blocks = {'max': [], 'gt': [], 'image': []}

    def add(self, name, group, kind, label, logits, det_logit, truth):
        require(bool(truth.any()) == bool(label), 'GT/label inconsistency: ' + str(name))
        prob = E.stable_sigmoid(logits)
        p, q = self.tools.histograms_for_image(prob, np.ones_like(truth), truth)
        for k, v in (('name', name), ('group', group), ('kind', kind), ('labels', label), ('pos_hist', p), ('neg_hist', q),
                     ('detection_probability', float(E.stable_sigmoid(np.array([det_logit]))[0])),
                     ('exact_pixel_AP', self.tools.exact_average_precision(logits.ravel(), truth.ravel()) if label else -1.)):
            self.d[k].append(v)
        mx, g = block_stats(prob, truth.astype(np.float32))
        i = len(self.d['labels']) - 1
        self.blocks['max'].append(mx.astype(np.float32)); self.blocks['gt'].append(g.astype(np.float32))
        self.blocks['image'].append(np.full(len(mx), i, np.int32))

    def arrays(self):
        a = {'name': np.asarray(self.d['name']), 'group': np.asarray(self.d['group']), 'kind': np.asarray(self.d['kind']),
             'labels': np.asarray(self.d['labels'], np.int8), 'pos_hist': np.stack(self.d['pos_hist']).astype(np.int64),
             'neg_hist': np.stack(self.d['neg_hist']).astype(np.int64),
             'detection_probability': np.asarray(self.d['detection_probability'], np.float32),
             'exact_pixel_AP': np.asarray(self.d['exact_pixel_AP'], np.float64)}
        return a, {k: np.concatenate(v) for k, v in self.blocks.items()}


# ------------------------------------------------------------------ metrics
def pixel(a, t, sel=None):
    k = int(round(t * 1000)); L = a['labels'] == 1
    if sel is not None: L = L & sel
    A = (a['labels'] == 0)
    pos, neg = a['pos_hist'], a['neg_hist']; tp = pos[:, k:].sum(1); fp = neg[:, k:].sum(1); gt = pos.sum(1)
    f1 = 2 * tp / np.maximum(gt + tp + fp, 1)
    return {'threshold': float(t), 'macro_f1': float(f1[L].mean()),
            'pooled_f1': float(2 * tp[L].sum() / max(gt[L].sum() + tp[L].sum() + fp[L].sum(), 1)),
            'zero_overlap': int((L & (tp == 0)).sum()), 'tampered_images': int(L.sum()),
            'Au_pixel_FP': float(fp[A].sum() / max(pos[A].sum() + neg[A].sum(), 1)), 'per_image': f1}


def auc(scores, y):
    order = np.argsort(scores, kind='mergesort'); s = scores[order]; ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]: j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    n1 = y.sum(); n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def detection(a, t):
    s, y = a['detection_probability'], a['labels'] == 1; p = s >= t
    tpr = (p & y).sum() / y.sum(); tnr = (~p & ~y).sum() / (~y).sum()
    return {'threshold': float(t), 'accuracy': float((p == y).mean()), 'balanced_accuracy': float((tpr + tnr) / 2),
            'Au_flagged': int((p & ~y).sum()), 'Au_total': int((~y).sum()), 'Tp_missed': int((~p & y).sum()), 'Tp_total': int(y.sum())}


def block_f1(blocks, labels, t):
    s, g, im = blocks['max'], blocks['gt'], blocks['image']
    n = len(labels); L = labels == 1; A = ~L; G = g > 0; P = s >= t; nb = np.bincount(im, minlength=n)
    tp = np.bincount(im, weights=P & G, minlength=n); fp = np.bincount(im, weights=P & ~G, minlength=n)
    fn = np.bincount(im, weights=~P & G, minlength=n); valid = L & (tp + fn > 0)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return {'threshold': float(t), 'macro_block_F1': float(f1[valid].mean()), 'Au_block_FP': float(fp[A].sum() / nb[A].sum())}


def ci(values, groups=None, n=BOOTSTRAP, seed=67):
    rng = np.random.default_rng(seed); means = []
    if groups is None:
        for _ in range(n): means.append(values[rng.integers(0, len(values), len(values))].mean())
    else:
        ug = np.unique(groups); idx = {g: np.flatnonzero(groups == g) for g in ug}
        for _ in range(n): means.append(values[np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])].mean())
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def evaluate(a, blocks, thr, clustered):
    L = a['labels'] == 1
    prim, fixed, low = pixel(a, thr['threshold_primary']), pixel(a, 0.5), pixel(a, thr['threshold_low_miss'])
    out = {'macro_f1_primary': prim['macro_f1'], 'macro_f1_0.5': fixed['macro_f1'], 'macro_f1_low_miss': low['macro_f1'],
           'pooled_f1_primary': prim['pooled_f1'], 'pooled_f1_0.5': fixed['pooled_f1'],
           'macro_f1_primary_CI95': ci(prim['per_image'][L], a['group'][L] if clustered else None),
           'macro_AP': float(a['exact_pixel_AP'][L].mean()),
           'block32_F1': block_f1(blocks, a['labels'], thr['block32_threshold'])['macro_block_F1'],
           'zero_overlap': prim['zero_overlap'], 'tampered_images': prim['tampered_images'], 'Au_pixel_FP': prim['Au_pixel_FP'],
           'detection_AUC': auc(a['detection_probability'].astype(np.float64), L.astype(int)),
           'detection_frozen': detection(a, thr['detection_threshold']), 'detection_0.5': detection(a, 0.5),
           'thresholds': {k: thr[k] for k in ('threshold_primary', 'threshold_low_miss', 'block32_threshold', 'detection_threshold')}}
    kinds = sorted(set(a['kind'][L]) - {''})
    if len(kinds) > 1:
        out['per_type'] = {k: {'macro_f1_primary': pixel(a, thr['threshold_primary'], a['kind'] == k)['macro_f1'],
                               'pooled_f1_0.5': pixel(a, 0.5, a['kind'] == k)['pooled_f1'],
                               'images': int((L & (a['kind'] == k)).sum())} for k in kinds}
    return out


# ------------------------------------------------------------------ parts
def imd_test_rows():
    """IMD2020 Test rows from the frozen SPLIT.py test.csv (as 05_TEST), SHA256 checked."""
    root, _, summary = E.load_split(T03.SPLIT_DIR)
    p = Path(T03.SPLIT_DIR) / 'test.csv'
    require(E.sha256(p) == summary['splits']['test']['sha256'], 'test.csv changed after SPLIT.py')
    with p.open(encoding='utf-8-sig', newline='') as stream:
        rows = [dict(r, label=int(r['label']), width=int(r['width']), height=int(r['height'])) for r in csv.DictReader(stream)]
    require(all(r['split'] == 'test' for r in rows) and len(rows) == summary['splits']['test']['images'], 'Bad test.csv')
    return root, rows


class Guard:
    """Only the listed IMD2020 Test files may be opened (as 05_TEST)."""
    def __init__(self, root, rows):
        self.root = Path(root).resolve(); self.reads = 0; self.blocked = []
        self.allowed = {(self.root / r['image']).resolve() for r in rows} | {(self.root / r['mask']).resolve() for r in rows if r['mask']}

    def path(self, relative):
        p = (self.root / relative).resolve()
        if p not in self.allowed:
            self.blocked.append(str(p)); raise RuntimeError('Blocked read: ' + str(p))
        self.reads += 1
        return p


def part_done(part):
    f = HERE / 'reports' / 'test67_FULL' / part / 'summary.json'
    return f.is_file() and read_json(f).get('status') == 'PART_PASSED'


def run(log):
    T03.verify_recipe()
    frozen_path, choice = frozen_choice()
    log('Frozen choice:', frozen_path.parent.name, '| frozen on', choice['frozen_on'], '|', choice['config'])
    todo = [p for p in PARTS if MODE == 'SMOKE' or not part_done(p)]
    for p in PARTS:
        if p not in todo: log(f'Part {p}: already passed - skipped (one run only)')
    if not todo:
        log('All parts already done.'); return finish(choice, log)
    root = HERE / 'reports' / ('test67_FULL' if MODE == 'FULL' else datetime.now().strftime('test67_SMOKE_%Y%m%d_%H%M%S'))

    import cv2, torch, torchvision
    from torch import nn
    srm, recipe, tools = T03.load_casia_modules()
    device = E.setup_cuda(torch, 2026)
    models = load_models(choice, torch, torchvision, nn, srm, log, device)
    s60 = module_at('stage60_for67', STAGE60); s63 = module_at('stage63_for67', STAGE63)
    e52 = module_at('ens52_for67', s60.CODE_DIR / '52_ensemble_tta.py')
    native, evaluation, common = e52.native, e52.evaluation, e52.common
    pol = common.read_json(e52.CODE51 / 'reference' / 'approved_frozen_policy50.json')
    records = {r['entry_id']: r for r in pol['all12_policies']}
    entries = {x['id']: x for x in common.read_json(e52.CODE51 / 'reference' / 'checkpoints49.json')}
    engine, _ = e52.load_models(entries, records, e52.PROJECT_ROOT, torch, cv2)   # CASIA paths + read audit only
    thr = choice['frozen_per_dataset']

    def progress(part, i, n, t0):
        if i == 0 or (i + 1) % 50 == 0 or i + 1 == n:
            el = (time.perf_counter() - t0) / 60
            log(f'  {part} {i + 1}/{n} | {el:.1f} min | about {el / (i + 1) * (n - i - 1):.0f} min left')
        if (i + 1) % 100 == 0: gc.collect(); torch.cuda.empty_cache()

    for part in todo:
        folder = root / part; folder.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter(); log('=' * 60, f'\nPART {part} | {MODE}')
        with engine.gpu_lock(e52.PROJECT_ROOT):
            if part in ('v2_test', 'v2_test_jpeg'):
                rows = evaluation.evaluation_inventory(
                    native.read_csv(engine.ORIGINAL_DATASET / 'split_manifest.csv'),
                    native.read_csv(engine.ORIGINAL_DATASET / 'materialized_manifest_original.csv'),
                    native.read_csv(engine.GEOMETRY_CSV), native.read_csv(engine.ORIGINAL_DATASET / 'reports/file_checksums.csv'),
                    native.read_csv(engine.PROCESSED_DATASET / 'materialized_manifest_512.csv'), 'test')
                if MODE == 'SMOKE': rows = common.select_smoke(rows)
                conds = ('original',) if part == 'v2_test' else tuple(f'Q{q}' for q in QUALITIES)
                cols = {c: Collector(tools) for c in conds}
                audit_dir = folder / 'read_audit'; audit_dir.mkdir(exist_ok=True)
                audit = evaluation.SplitReadAudit(rows, engine.ORIGINAL_DATASET, engine.PROCESSED_DATASET, audit_dir, 'test')
                try:
                    data = evaluation.EvaluationDataset(rows, audit, engine.ORIGINAL_DATASET, engine.PROCESSED_DATASET, None, cv2)
                    log(f'CASIA v2 Test images: {len(rows)} | conditions {conds}')
                    for i in range(len(rows)):
                        row, rgb, gt = data[i]; truth = gt > 0
                        for c in conds:
                            image = rgb if c == 'original' else s63.recompress(rgb, int(c[1:]), cv2)
                            lg, dt = ensemble(models, image, device, torch)
                            cols[c].add(row['filename'], row['filename'], row.get('tamper_type', ''), int(row['class'] == 'Tp'), lg, dt, truth)
                        progress(part, i, len(rows), t0)
                    require(not audit.blocked, 'Unexpected read attempt'); audit_info = audit.summary()
                finally:
                    audit.close()
                results = {}
                for c, col in cols.items():
                    a, b = col.arrays(); np.savez_compressed(folder / f'{c}_histograms.npz', **a)
                    results[c] = evaluate(a, b, thr['CASIA'], clustered=False)
                extra = {'read_audit': audit_info}
            elif part == 'imd_test':
                imd_root, rows = imd_test_rows()
                if MODE == 'SMOKE': rows = E.smoke_subset(rows, 3, 3)
                guard = Guard(imd_root, rows)                          # only these Test files are readable here
                col = Collector(tools); log(f'IMD2020 Test images: {len(rows)}')
                for i, row in enumerate(rows):
                    rgb, mask = E.load_pair(row, guard)
                    lg, dt = ensemble(models, rgb, device, torch)
                    col.add(row['image'], row['group'], '', row['label'], lg, dt, mask > 0)
                    progress(part, i, len(rows), t0)
                require(not guard.blocked, 'Unexpected read attempt')
                a, b = col.arrays(); np.savez_compressed(folder / 'original_histograms.npz', **a)
                results = {'original': evaluate(a, b, thr['IMD2020'], clustered=True)}
                extra = {'read_guard': {'IMD_test_file_reads': guard.reads, 'blocked_attempts': len(guard.blocked)}}
            else:   # v1
                rows, excluded = s60.build_inventory(native)
                if MODE == 'SMOKE': rows = s60.select_smoke(rows)
                col = Collector(tools); notes = []; log(f'CASIA v1 images: {len(rows)} {dict(Counter(r["tamper_type"] for r in rows))}')
                for i, row in enumerate(rows):
                    rgb, gt = s60.read_pair(row, cv2, native, notes)
                    lg, dt = ensemble(models, rgb, device, torch)
                    col.add(row['filename'], row['filename'], row['tamper_type'] if row['class'] == 'Tp' else '',
                            int(row['class'] == 'Tp'), lg, dt, gt > 0)
                    progress(part, i, len(rows), t0)
                a, b = col.arrays(); np.savez_compressed(folder / 'original_histograms.npz', **a)
                results = {'original': evaluate(a, b, thr['CASIA'], clustered=False)}
                extra = {'excluded': excluded, 'non_binary_masks': notes}
        summary = {'status': 'PART_PASSED' if MODE == 'FULL' else 'PART_SMOKE_PASSED', 'part': part, 'mode': MODE,
                   'results': results, 'old_model_reference': OLD.get(part), 'minutes': (time.perf_counter() - t0) / 60,
                   'frozen_choice': str(frozen_path), 'program_sha256': E.sha256(Path(__file__)),
                   'thresholds_chosen_here': False, 'weights_updated': False, **extra}
        E.atomic_json(folder / 'summary.json', summary)
        for c, r in results.items():
            df, d5 = r['detection_frozen'], r['detection_0.5']
            log(f"{part} {c}: F1 {r['macro_f1_primary']:.4f} (CI {r['macro_f1_primary_CI95'][0]:.3f}-{r['macro_f1_primary_CI95'][1]:.3f}) "
                f"| F1@.5 {r['macro_f1_0.5']:.4f} | pooled@.5 {r['pooled_f1_0.5']:.4f} | AP {r['macro_AP']:.4f} | "
                f"block32 {r['block32_F1']:.4f} | AUC {r['detection_AUC']:.4f} | zero {r['zero_overlap']}/{r['tampered_images']}")
            log(f"   detection frozen {df['threshold']:.3f}: acc {df['accuracy']:.3f} bal {df['balanced_accuracy']:.3f} "
                f"Au flagged {df['Au_flagged']}/{df['Au_total']} Tp missed {df['Tp_missed']}/{df['Tp_total']} | at 0.5: "
                f"acc {d5['accuracy']:.3f} bal {d5['balanced_accuracy']:.3f} Au flagged {d5['Au_flagged']}/{d5['Au_total']}")
            for k, v in r.get('per_type', {}).items():
                log(f"   {k}: F1 {v['macro_f1_primary']:.4f} | pooled@.5 {v['pooled_f1_0.5']:.4f} | n {v['images']}")
        log(f'PART {part} {summary["status"]} | {summary["minutes"]:.0f} min')
    if MODE == 'FULL':
        finish(choice, log)
    else:
        log("STATUS = TEST67_SMOKE_PASSED | now set MODE = 'FULL' (about 6 h, leave it overnight)")


def finish(choice, log):
    if not all(part_done(p) for p in PARTS):
        log('Some parts are not finished yet - press F5 again to continue.'); return
    parts = {p: read_json(HERE / 'reports' / 'test67_FULL' / p / 'summary.json') for p in PARTS}
    table = []
    for p in ('v2_test', 'imd_test', 'v1'):
        r = parts[p]['results']['original']; o = OLD[p]
        table.append({'test_set': p, 'new_macro_f1_primary': r['macro_f1_primary'], 'old_macro_f1_primary': o['macro_f1_primary'],
                      'new_macro_f1_0.5': r['macro_f1_0.5'], 'old_macro_f1_0.5': o['macro_f1_0.5'],
                      'new_pooled_f1_0.5': r['pooled_f1_0.5'], 'new_AP': r['macro_AP'], 'new_detection_AUC': r['detection_AUC'],
                      'old_detection_AUC': o['detection_AUC']})
    jpeg = {c: parts['v2_test_jpeg']['results'][c]['macro_f1_primary'] for c in parts['v2_test_jpeg']['results']}
    E.atomic_json(HERE / 'reports' / 'test67_FULL' / 'summary.json',
                  {'status': 'TEST67_FULL_PASSED', 'final_model': choice['config'], 'new_vs_old': table,
                   'v2_test_original_vs_compressed': {'original': parts['v2_test']['results']['original']['macro_f1_primary'], **jpeg},
                   'parts': {p: s['results'] for p, s in parts.items()}})
    log('\nFINAL MODEL vs OLD MODELS (macro pixel F1 at each model\'s own frozen threshold)')
    for t in table:
        log(f"  {t['test_set']:9s} new {t['new_macro_f1_primary']:.4f} | old {t['old_macro_f1_primary']:.4f} | "
            f"new@.5 {t['new_macro_f1_0.5']:.4f} old@.5 {t['old_macro_f1_0.5']:.4f} | AUC new {t['new_detection_AUC']:.3f} old {t['old_detection_AUC']:.3f}")
    log('  CASIA v2 Test compressed: ' + ' | '.join(f'{k} {v:.4f}' for k, v in jpeg.items()))
    log('STATUS = TEST67_FULL_PASSED | send reports\\test67_FULL\\summary.json and run_log.txt')


def main():
    E.require(MODE in ('SMOKE', 'FULL'), "MODE must be 'SMOKE' or 'FULL'")
    (HERE / 'reports').mkdir(exist_ok=True)
    log = E.Logger(HERE / 'reports' / f'test67_{MODE}_run_log.txt')
    log('STAGE67 one-time Test |', MODE, '|', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    try:
        run(log)
    except BaseException as error:
        E.atomic_json(HERE / 'reports' / f'test67_{MODE}_failure.json', {'error': str(error), 'traceback': traceback.format_exc()})
        log('STATUS = TEST67_FAILED |', error)
        raise


if __name__ == '__main__':
    main()
