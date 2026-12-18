"""Stage22c - ONE-TIME Test of the control runs for seeds 2027 and 2028, then the 3-seed analysis (2026, 2027, 2028).
Run in Python IDLE with F5.   MODE = 'SMOKE' (a few images per part)  ->  MODE = 'FULL' (about 2-3 h).
Run it ONLY after orig_r34_seed2028_FULL100 has finished, and when nothing else uses the GPU.
A part that already passed is skipped, so after a crash press F5 again.

Pairs (each pair differs ONLY in the training/validation files; same model, recipe, epochs and seed):
  seed s: Control-O = 22_ORIG_CONTROL\\...\\orig_r34_seed<s>_FULL100  vs  Model-Q member = 10_Q95_TRAIN\\...\\q95_r34_seed<s>_FULL100
  Seed 2026 was tested once by stage22b (reports\\test22b_FULL); its saved results are reused, not recomputed.
  Seeds 2027 and 2028 are tested here with exactly the stage22b procedure (one pass, no flips, tiles 512 / stride 384,
  each model's own frozen single-model thresholds from its freeze_policy.json, CASIA thresholds also for CASIA v1).
Analysis fixed BEFORE running (predeclared; nothing is chosen here):
  - per seed: macro F1 (frozen thr), F1 at 0.5, pixel AP for both models on 5 test sets
  - mean and SD over the 3 seeds
  - format drop = F1(original files) - F1(re-saved Q95 files), per model and seed, for CASIA v2 and IMD2020
  - paired bootstrap on the per-image difference averaged over the 3 seeds:
      (a) Model-Q member minus Control-O on each test set
      (b) drop of Control-O minus drop of Model-Q member (CASIA v2, IMD2020)
    10,000 resamples, seed 2026, clustered by group for CASIA v2 / IMD2020, per image for CASIA v1
Put this file in   C:\\Users\\ASUS\\OneDrive\\Pictures\\IMD2020بري فاينل\\22_ORIG_CONTROL\\22c_TEST_CONTROL_SEEDS.py
Results: 22_ORIG_CONTROL\\reports\\test22c_FULL\\<part>\\ + seeds_table.csv + seeds_bootstrap.csv + summary.json + run log.
"""
from collections import Counter
from datetime import datetime
from pathlib import Path
import csv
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
MODE = 'SMOKE'         # 'SMOKE' -> 'FULL'
# =======================

SEEDS = (2026, 2027, 2028)
NEW_SEEDS = (2027, 2028)                  # tested here; 2026 comes from stage22b
TESTS = ('orig_casia', 'orig_imd', 'q95_casia', 'q95_imd', 'v1')
MODELS = {}
for _s in SEEDS:
    MODELS[f'ctrl{_s}'] = (BASE / '22_ORIG_CONTROL', f'orig_r34_seed{_s}_FULL100')
    MODELS[f'q{_s}'] = (BASE / '10_Q95_TRAIN', f'q95_r34_seed{_s}_FULL100')
PARTS = tuple(f'{m}{s}_{t}' for s in NEW_SEEDS for m in ('ctrl', 'q') for t in TESTS)
B, SEED = 10000, 2026


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    return m


S15 = module_at('stage15_for22c', BASE / '15_Q95_TEST' / '15_TEST_Q95.py')     # its main() is not run
S67, E, T03 = S15.S67, S15.E, S15.T03
require, read_json = E.require, S15.read_json
OUT = HERE / 'reports' / 'test22c_FULL'
OUT22B = HERE / 'reports' / 'test22b_FULL'


def policy(kind):
    root, run = MODELS[kind]
    p = read_json(root / 'reports' / run / 'freeze_policy.json')
    s = read_json(root / 'reports' / run / 'summary.json')
    require(p.get('valid') and not p.get('smoke_only') and not p.get('uses_TTA'), f'{kind}: freeze policy not valid')
    require(s.get('status') == 'JOINT_FULL_PASSED' and not s.get('test_evaluated'), f'{kind}: run did not pass')
    ckpt = root / 'checkpoints' / run / 'best_checkpoint.pt'
    return ckpt, p


def load_model(kind, torch, torchvision, nn, srm, log, device):
    ckpt, p = policy(kind)
    require(E.sha256(ckpt) == p['checkpoint_sha256'], f'{kind}: checkpoint differs from its freeze policy')
    T03.MODEL = 'r34'
    make, _, count = T03.initial_state(torch, torchvision, nn, srm, log)
    saved = torch.load(ckpt, map_location='cpu', weights_only=True)
    require(saved.get('purpose') == 'JOINT_CASIA_IMD_NATIVE_BEST_EMA' and saved.get('epoch') == p['epoch'],
            f'{kind}: wrong checkpoint')
    model = make(); model.load_state_dict(saved['model_state_dict'], strict=True); del saved
    require(sum(q.numel() for q in model.parameters()) == count, 'Parameter count changed')
    log(f"Loaded {kind}: {MODELS[kind][1]} | epoch {p['epoch']} | SHA256 matches | thresholds {p['thresholds_single_model']}")
    return model.to(device).eval(), p['thresholds_single_model']


def thresholds(t):
    return {'threshold_primary': t, 'threshold_low_miss': t, 'block32_threshold': 0.5, 'detection_threshold': 0.5}


def part_done(part):
    f = OUT / part / 'summary.json'
    return f.is_file() and read_json(f).get('status') == 'PART_PASSED'


def run(log):
    T03.verify_recipe()
    for kind in MODELS:
        policy(kind)
    for kind in ('ctrl', 'q'):                       # seed 2026 results must exist from stage22b
        for t in TESTS:
            f = OUT22B / f'{kind}_{t}' / 'summary.json'
            require(f.is_file() and read_json(f).get('status') == 'PART_PASSED'
                    and read_json(f).get('model') == MODELS[f'{kind}2026'][1], f'stage22b result missing: {kind}_{t}')
    todo = [p for p in PARTS if MODE == 'SMOKE' or not part_done(p)]
    for p in PARTS:
        if p not in todo:
            log(f'Part {p}: already passed - skipped (one run only)')
    root = OUT if MODE == 'FULL' else HERE / 'reports' / datetime.now().strftime('test22c_SMOKE_%Y%m%d_%H%M%S')
    if todo:
        import cv2, torch, torchvision
        from torch import nn
        srm, recipe, tools = T03.load_casia_modules()
        device = E.setup_cuda(torch, 2026)
        loaded = {}
        for part in todo:
            kind, rest = part.split('_', 1)
            if kind not in loaded:
                loaded.clear(); gc.collect(); torch.cuda.empty_cache()
                loaded[kind] = load_model(kind, torch, torchvision, nn, srm, log, device)
            model, thr = loaded[kind]
            folder = root / part; folder.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter(); log('=' * 60, f'\nPART {part} | {MODE}')
            col = S67.Collector(tools)
            if rest == 'v1':
                s60 = module_at('stage60_for22c', S15.STAGE60)
                e52 = module_at('ens52_for22c', s60.CODE_DIR / '52_ensemble_tta.py')
                rows, excluded = s60.build_inventory(e52.native)
                if MODE == 'SMOKE':
                    rows = s60.select_smoke(rows)
                notes = []
                log(f'CASIA v1 images: {len(rows)} {dict(Counter(r["tamper_type"] for r in rows))}')
                for i, row in enumerate(rows):
                    rgb, gt = s60.read_pair(row, cv2, e52.native, notes)
                    lg, dt = S67.infer(model, rgb, device, torch)
                    col.add(row['filename'], row['filename'], row['tamper_type'] if row['class'] == 'Tp' else '',
                            int(row['class'] == 'Tp'), lg, dt, gt > 0)
                    if i == 0 or (i + 1) % 200 == 0 or i + 1 == len(rows):
                        log(f'  {part} {i + 1}/{len(rows)} | {(time.perf_counter() - t0) / 60:.1f} min')
                a, b = col.arrays(); np.savez_compressed(folder / 'histograms.npz', **a)
                results = S67.evaluate(a, b, thresholds(thr['CASIA']), clustered=False)
                extra = {'excluded': len(excluded), 'mask_notes': len(notes)}
            else:
                version, ds = rest.split('_')
                dataset = 'CASIA' if ds == 'casia' else 'IMD2020'
                rows = S15.test_rows(dataset, 'q95' if version == 'q95' else 'original')
                if MODE == 'SMOKE':
                    rows = E.smoke_subset(rows, 3, 3)
                guard = S15.TestGuard(S15.Q.DATA_ROOT, rows)
                fmt = Counter(Path(r['image']).suffix.lower() for r in rows)
                log(f'{dataset} Test ({version} files): {len(rows)} images | formats {dict(fmt)}')
                for i, row in enumerate(rows):
                    rgb, mask = E.load_pair(row, guard)
                    lg, dt = S67.infer(model, rgb, device, torch)
                    col.add(row['name'], row['group'], row['kind'], row['label'], lg, dt, mask > 0)
                    if i == 0 or (i + 1) % 200 == 0 or i + 1 == len(rows):
                        log(f'  {part} {i + 1}/{len(rows)} | {(time.perf_counter() - t0) / 60:.1f} min')
                    if (i + 1) % 100 == 0:
                        gc.collect(); torch.cuda.empty_cache()
                require(not guard.blocked, 'Unexpected read attempt')
                a, b = col.arrays(); np.savez_compressed(folder / 'histograms.npz', **a)
                results = S67.evaluate(a, b, thresholds(thr[dataset]), clustered=(dataset == 'IMD2020'))
                extra = {'read_guard': {'test_file_reads': guard.reads, 'blocked_attempts': len(guard.blocked)},
                         'formats': dict(fmt)}
            summary = {'status': 'PART_PASSED' if MODE == 'FULL' else 'PART_SMOKE_PASSED', 'part': part, 'mode': MODE,
                       'model': MODELS[kind][1], 'tta': 'none', 'results': results,
                       'minutes': (time.perf_counter() - t0) / 60, 'program_sha256': E.sha256(Path(__file__)),
                       'thresholds_chosen_here': False, 'weights_updated': False, **extra}
            E.atomic_json(folder / 'summary.json', summary)
            r = results
            log(f"{part}: F1 {r['macro_f1_primary']:.4f} (thr {r['thresholds']['threshold_primary']:.3f}) | "
                f"F1@.5 {r['macro_f1_0.5']:.4f} | pooled@.5 {r['pooled_f1_0.5']:.4f} | AP {r['macro_AP']:.4f} | "
                f"AUC {r['detection_AUC']:.4f} | zero {r['zero_overlap']}/{r['tampered_images']}")
            for k, v in r.get('per_type', {}).items():
                log(f"   {k}: F1 {v['macro_f1_primary']:.4f} | pooled@.5 {v['pooled_f1_0.5']:.4f} | n {v['images']}")
            log(f'PART {part} {summary["status"]} | {summary["minutes"]:.0f} min')
            del col, a, b; gc.collect()
    if MODE == 'SMOKE':
        log("STATUS = TEST22c_SMOKE_PASSED | now set MODE = 'FULL' (about 2-3 h)"); return
    finish(log)


# ------------------------------------------------------------------ paired bootstrap (same code as stage21)
def f1(a, t):
    k = int(round(t * 1000))
    tp = a['pos_hist'][:, k:].sum(1); fp = a['neg_hist'][:, k:].sum(1); gt = a['pos_hist'].sum(1)
    return 2 * tp / np.maximum(gt + tp + fp, 1)


def boot(diff, groups):
    rng = np.random.default_rng(SEED)
    ug, inv = np.unique(groups, return_inverse=True)
    gsum = np.bincount(inv, weights=diff); gcnt = np.bincount(inv)
    m = np.empty(B)
    for b in range(B):
        c = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))
        m[b] = (c * gsum).sum() / (c * gcnt).sum()
    return np.percentile(m, [2.5, 97.5])


def part_dir(kind, seed, test):
    return OUT22B / f'{kind}_{test}' if seed == 2026 else OUT / f'{kind}{seed}_{test}'


def finish(log):
    if not all(part_done(p) for p in PARTS):
        log('Some parts are not finished yet - press F5 again to continue.'); return
    import csv
    R = {(k, s, t): read_json(part_dir(k, s, t) / 'summary.json')['results'] for k in ('ctrl', 'q') for s in SEEDS for t in TESTS}
    names = {'orig_casia': 'CASIA v2 original', 'q95_casia': 'CASIA v2 Q95', 'orig_imd': 'IMD2020 original',
             'q95_imd': 'IMD2020 Q95', 'v1': 'CASIA v1'}
    table = []
    log('\nPER SEED - macro pixel F1 at each model\'s own frozen threshold (Test, single models, no TTA)')
    log('  test set            seed  Control-O  Model-Q member  diff (Q - O)')
    for t in TESTS:
        for s in SEEDS:
            o = R[('ctrl', s, t)]['macro_f1_primary']; q = R[('q', s, t)]['macro_f1_primary']
            log(f'  {names[t]:18s}  {s}  {o:.4f}     {q:.4f}          {q - o:+.4f}')
            table.append({'test': t, 'seed': s, 'control_O': round(o, 4), 'model_Q_member': round(q, 4), 'diff': round(q - o, 4),
                          'control_O_F1_0.5': round(R[('ctrl', s, t)]['macro_f1_0.5'], 4),
                          'model_Q_F1_0.5': round(R[('q', s, t)]['macro_f1_0.5'], 4),
                          'control_O_AP': round(R[('ctrl', s, t)]['macro_AP'], 4), 'model_Q_AP': round(R[('q', s, t)]['macro_AP'], 4)})
    log('\nMEAN +- SD over 3 seeds (macro F1, frozen thresholds)')
    for t in TESTS:
        o = np.array([R[('ctrl', s, t)]['macro_f1_primary'] for s in SEEDS]); q = np.array([R[('q', s, t)]['macro_f1_primary'] for s in SEEDS])
        log(f'  {names[t]:18s}  Control-O {o.mean():.4f} +- {o.std(ddof=1):.4f} | Model-Q member {q.mean():.4f} +- {q.std(ddof=1):.4f}')
    log('\nFORMAT DROP per seed = F1(original) - F1(re-saved Q95)')
    for ds in ('casia', 'imd'):
        for k, label in (('ctrl', 'Control-O'), ('q', 'Model-Q member')):
            d = np.array([R[(k, s, f'orig_{ds}')]['macro_f1_primary'] - R[(k, s, f'q95_{ds}')]['macro_f1_primary'] for s in SEEDS])
            log(f'  {ds:5s} {label:15s} ' + ' '.join(f'{x:+.4f}' for x in d) + f' | mean {d.mean():+.4f} +- {d.std(ddof=1):.4f}')

    def load(k, s, t):
        return dict(np.load(part_dir(k, s, t) / 'histograms.npz'))

    def per_image(a, metric, thr):
        return a['exact_pixel_AP'] if metric == 'AP' else f1(a, thr if metric == 'F1 frozen thr' else 0.5)

    H = {(k, s, t): load(k, s, t) for k in ('ctrl', 'q') for s in SEEDS for t in TESTS}
    ref = {t: H[('ctrl', 2026, t)] for t in TESTS}
    for key, a in H.items():                                   # align every part to the same image order
        r = ref[key[2]]; pos = {n: i for i, n in enumerate(a['name'])}
        idx = np.array([pos[n] for n in r['name']])
        H[key] = {kk: vv[idx] for kk, vv in a.items()}
        require((H[key]['labels'] == r['labels']).all(), f'{key}: labels differ')
    thr = {(k, s, t): R[(k, s, t)]['thresholds']['threshold_primary'] for k in ('ctrl', 'q') for s in SEEDS for t in TESTS}
    rows = []
    for t in TESTS:
        r = ref[t]; L = r['labels'] == 1; grp = (r['name'] if t == 'v1' else r['group'])[L]
        for metric in ('F1 frozen thr', 'F1 at 0.5', 'AP'):
            d = np.mean([per_image(H[('q', s, t)], metric, thr[('q', s, t)]) - per_image(H[('ctrl', s, t)], metric, thr[('ctrl', s, t)])
                         for s in SEEDS], axis=0)[L]
            ci = boot(d, grp)
            rows.append({'comparison': 'Model-Q member minus Control-O (mean of 3 seeds)', 'test': t, 'metric': metric,
                         'tampered': int(L.sum()), 'diff': round(float(d.mean()), 4), 'ci_low': round(float(ci[0]), 4),
                         'ci_high': round(float(ci[1]), 4), 'significant': 'yes' if ci[0] > 0 or ci[1] < 0 else 'no'})
    for ds in ('casia', 'imd'):
        r = ref[f'orig_{ds}']; L = r['labels'] == 1; grp = r['group'][L]
        for metric in ('F1 frozen thr', 'F1 at 0.5', 'AP'):
            def drop(k):
                return np.mean([per_image(H[(k, s, f'orig_{ds}')], metric, thr[(k, s, f'orig_{ds}')])
                                - per_image(H[(k, s, f'q95_{ds}')], metric, thr[(k, s, f'q95_{ds}')]) for s in SEEDS], axis=0)[L]
            dO, dQ = drop('ctrl'), drop('q')
            for label, d in (('drop of Control-O', dO), ('drop of Model-Q member', dQ), ('drop of Control-O minus drop of Model-Q member', dO - dQ)):
                ci = boot(d, grp)
                rows.append({'comparison': label + ' (mean of 3 seeds)', 'test': f'orig_{ds} -> q95_{ds}', 'metric': metric,
                             'tampered': int(L.sum()), 'diff': round(float(d.mean()), 4), 'ci_low': round(float(ci[0]), 4),
                             'ci_high': round(float(ci[1]), 4), 'significant': 'yes' if ci[0] > 0 or ci[1] < 0 else 'no'})
    for name, data in (('seeds_table.csv', table), ('seeds_bootstrap.csv', rows)):
        with (OUT / name).open('w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    E.atomic_json(OUT / 'summary.json', {'status': 'TEST22c_FULL_PASSED', 'seeds': list(SEEDS), 'per_seed': table, 'bootstrap': rows})
    log('\nPaired bootstrap on per-image differences averaged over the 3 seeds (95% CI):')
    for r in rows:
        log(f"  {r['comparison'][:52]:52s} {r['test']:22s} {r['metric']:13s} {r['diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] {r['significant']}")
    log('STATUS = TEST22c_FULL_PASSED | send reports\\test22c_FULL_run_log.txt')


def main():
    require(MODE in ('SMOKE', 'FULL'), "MODE must be 'SMOKE' or 'FULL'")
    (HERE / 'reports').mkdir(exist_ok=True)
    log = E.Logger(HERE / 'reports' / f'test22c_{MODE}_run_log.txt')
    log('STAGE22c CONTROL TEST, SEEDS 2027 + 2028 |', MODE, '|', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    try:
        run(log)
    except BaseException as error:
        log('STATUS = TEST22c_FAILED |', error); log(traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
