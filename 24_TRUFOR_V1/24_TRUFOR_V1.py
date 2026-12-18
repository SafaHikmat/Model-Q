"""Stage24 - TruFor (public weights) on CASIA v1.0, with exactly the same images, masks and metric code as our model.
Run in Python IDLE with F5. Test only: no training, no threshold is chosen, no weights change.

Why: a fair comparison with a published method under one protocol. TruFor's own training lists (in TruFor-main)
contain 847 of our 906 CASIA v2.0 test tampered images and all 398 IMD2020 test tampered images, so TruFor is
tested ONLY on CASIA v1.0 (not in its training). CASIA v1 and v2 share source photos; this affects both models.

Fixed BEFORE running (predeclared; the result is reported whatever it is):
  model      TruFor public weights  TruFor-main\\test_docker\\weights\\trufor.pth.tar  (their config trufor.yaml)
  images     stage60 inventory (Au 800 + Copy-Move 459 + Splicing 461), stage60 read_pair for the masks
  input      as TruFor's own loader: PIL RGB, float / 256, full image (no resize), batch 1
  output     tamper logit = pred[1] - pred[0] (softmax(pred)[1] = sigmoid of this); detection logit = TruFor 'det'
  metrics    stage67 Collector + evaluate (the same code as our model), all thresholds 0.5 (TruFor has none
             chosen on our validation set). AP and AUC need no threshold.
  conditions original   : original files, decoded with PIL (TruFor's way)
             Q100_420   : same JPEG 100 4:2:0 re-encoding as stage20b (OpenCV)
             Q100_444   : same JPEG 100 4:4:4 re-encoding as stage20b (OpenCV); only the chroma sampling differs
Order: MODE = 'SMOKE' (16 images, a few minutes) -> MODE = 'FULL' (1720 images x 3 conditions).
Run it ONLY when nothing else uses the GPU (after the control run has finished).
First install TruFor's 3 extra packages ONCE, in the IDLE Shell (not with py, which is another Python):
    import subprocess, sys; subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-deps', 'timm', 'yacs', 'pyyaml'])
  --no-deps keeps your CUDA PyTorch exactly as it is.
Put this file in  C:\\Users\\ASUS\\OneDrive\\Pictures\\IMD2020بري فاينل\\24_TRUFOR_V1\\24_TRUFOR_V1.py
Output (inside this folder): reports\\test24_FULL\\<condition>\\histograms.npz + summary.json, reports\\test24_FULL_run_log.txt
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
BASE = HERE.parent

# ======================= SETTINGS
MODE = 'FULL'      # 'SMOKE' -> 'FULL'
# =======================

TRUFOR = BASE / 'TruFor-main' / 'test_docker'
TRUFOR_SRC = TRUFOR / 'src'
WEIGHTS = TRUFOR / 'weights' / 'trufor.pth.tar'
CONDITIONS = ('original', 'Q100_420', 'Q100_444')
THR = {'threshold_primary': 0.5, 'threshold_low_miss': 0.5, 'block32_threshold': 0.5, 'detection_threshold': 0.5}


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    return m


S20B = module_at('stage20b_for24', BASE / '20_V1_JPEG' / '20b_V1_Q100_444.py')   # its main() is not run
S15, S67, E, T03 = S20B.S15, S20B.S67, S20B.E, S20B.T03
require, read_json = E.require, S20B.read_json
OUT = HERE / 'reports' / 'test24_FULL'


class Logger:
    def __init__(self, path):
        self.path = path

    def __call__(self, *parts):
        line = ' '.join(str(p) for p in parts)
        print(line)
        with self.path.open('a', encoding='utf-8') as fh:
            fh.write(line + '\n')


def load_trufor(torch, log):
    for pkg in ('yacs', 'timm', 'yaml'):
        require(importlib.util.find_spec(pkg) is not None,
                f'Package {pkg} is missing. In the IDLE Shell run once:  import subprocess, sys; '
                "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-deps', 'timm', 'yacs', 'pyyaml'])")
    require(WEIGHTS.is_file(), 'TruFor weights not found: ' + str(WEIGHTS))
    cfg = module_at('trufor_config', TRUFOR_SRC / 'config.py')._C      # TruFor's own config module
    loaded = sys.modules.get('models')
    require(loaded is None or str(TRUFOR_SRC) in str(getattr(loaded, '__file__', '')),
            'Another module called "models" is already loaded; restart IDLE and run again')
    sys.path.insert(0, str(TRUFOR_SRC))
    from models.cmx.builder_np_conf import myEncoderDecoder           # TruFor's own model
    cfg.defrost(); cfg.merge_from_file(str(TRUFOR_SRC / 'trufor.yaml'))
    cfg.TEST.MODEL_FILE = str(WEIGHTS); cfg.freeze()
    require(cfg.MODEL.NAME == 'detconfcmx', 'Unexpected TruFor model name: ' + cfg.MODEL.NAME)
    torch.backends.cudnn.benchmark = cfg.CUDNN.BENCHMARK               # same settings as trufor_test.py
    torch.backends.cudnn.deterministic = cfg.CUDNN.DETERMINISTIC
    torch.backends.cudnn.enabled = cfg.CUDNN.ENABLED
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    require(device != 'cpu', 'CUDA GPU not available')
    checkpoint = torch.load(str(WEIGHTS), map_location=torch.device(device), weights_only=False)
    model = myEncoderDecoder(cfg=cfg)
    model.load_state_dict(checkpoint['state_dict'])
    model = model.to(device).eval()
    log('TruFor loaded:', WEIGHTS.name, '| SHA256', E.sha256(WEIGHTS)[:16], '| backbone', cfg.MODEL.EXTRA.BACKBONE,
        '| params', f'{sum(p.numel() for p in model.parameters()):,}')
    return model, device


def infer(model, rgb, device, torch):
    x = torch.tensor(rgb.transpose(2, 0, 1), dtype=torch.float).unsqueeze(0) / 256.0   # as TruFor data_core.py
    with torch.no_grad():
        pred, conf, det, npp = model(x.to(device))
    pred = torch.squeeze(pred, 0).float()
    logit = (pred[1] - pred[0]).cpu().numpy().astype(np.float32)       # sigmoid(logit) = softmax(pred)[1]
    require(logit.shape == rgb.shape[:2], f'TruFor map size {logit.shape} differs from image {rgb.shape[:2]}')
    return logit, float(det.reshape(-1)[0].item())


def part_done(c):
    f = OUT / c / 'summary.json'
    return f.is_file() and read_json(f).get('status') == 'PART_PASSED'


def run(log):
    root = OUT if MODE == 'FULL' else HERE / 'reports' / datetime.now().strftime('test24_SMOKE_%Y%m%d_%H%M%S')
    todo = [c for c in CONDITIONS if MODE == 'SMOKE' or not part_done(c)]
    for c in CONDITIONS:
        if c not in todo:
            log(f'Condition {c}: already passed - skipped (one run only)')
    if todo:
        import cv2, torch
        from PIL import Image
        log('torch', torch.__version__, '| OpenCV', cv2.__version__)
        srm, recipe, tools = T03.load_casia_modules()                  # only for the shared metric tools
        model, device = load_trufor(torch, log)
        s60 = module_at('stage60_for24', S15.STAGE60)
        e52 = module_at('ens52_for24', s60.CODE_DIR / '52_ensemble_tta.py')
        rows, excluded = s60.build_inventory(e52.native)
        if MODE == 'SMOKE':
            rows = s60.select_smoke(rows)
        log(f'CASIA v1 images: {len(rows)} {dict(Counter(r["tamper_type"] for r in rows))} | excluded {len(excluded)}')
        for c in todo:
            folder = root / c; folder.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter(); log('=' * 60, f'\nCONDITION {c} | {MODE}')
            col = S67.Collector(tools); notes = []; decode_diff = []
            for i, row in enumerate(rows):
                rgb_cv, gt = s60.read_pair(row, cv2, e52.native, notes)
                if c == 'original':
                    image = np.array(Image.open(row['image_file']).convert('RGB'))
                    require(image.shape == rgb_cv.shape, 'PIL and OpenCV image sizes differ: ' + row['filename'])
                    decode_diff.append(float(np.abs(image.astype(np.int16) - rgb_cv.astype(np.int16)).mean()))
                else:
                    image = S20B.recompress(rgb_cv, 100, c.split('_')[1], cv2)
                lg, dt = infer(model, image, device, torch)
                col.add(row['filename'], row['filename'], row['tamper_type'] if row['class'] == 'Tp' else '',
                        int(row['class'] == 'Tp'), lg, dt, gt > 0)
                if i == 0 or (i + 1) % 100 == 0 or i + 1 == len(rows):
                    el = (time.perf_counter() - t0) / 60
                    log(f'  {c} {i + 1}/{len(rows)} | {el:.1f} min | about {el / (i + 1) * (len(rows) - i - 1):.0f} min left')
                if (i + 1) % 100 == 0:
                    gc.collect(); torch.cuda.empty_cache()
            a, b = col.arrays(); np.savez_compressed(folder / 'histograms.npz', **a)
            r = S67.evaluate(a, b, THR, clustered=False)
            summary = {'status': 'PART_PASSED' if MODE == 'FULL' else 'PART_SMOKE_PASSED', 'condition': c, 'mode': MODE,
                       'model': 'TruFor public weights (trufor.pth.tar)', 'weights_sha256': E.sha256(WEIGHTS),
                       'results': r, 'thresholds': THR, 'mask_notes': len(notes),
                       'pil_vs_opencv_mean_abs_diff': float(np.mean(decode_diff)) if decode_diff else None,
                       'minutes': (time.perf_counter() - t0) / 60, 'opencv': cv2.__version__, 'torch': torch.__version__,
                       'program_sha256': E.sha256(Path(__file__)), 'thresholds_chosen_here': False}
            E.atomic_json(folder / 'summary.json', summary)
            log(f"{c}: pooled@.5 {r['pooled_f1_0.5']:.4f} | macro@.5 {r['macro_f1_0.5']:.4f} | AP {r['macro_AP']:.4f} | "
                f"AUC {r['detection_AUC']:.4f} | zero {r['zero_overlap']}/{r['tampered_images']}")
            if decode_diff:
                log(f'   PIL vs OpenCV decoding: mean absolute pixel difference {np.mean(decode_diff):.3f}')
            for k, v in r.get('per_type', {}).items():
                log(f"   {k}: macro F1@.5 {v['macro_f1_primary']:.4f} | pooled@.5 {v['pooled_f1_0.5']:.4f} | n {v['images']}")
            log(f'CONDITION {c} {summary["status"]} | {summary["minutes"]:.0f} min')
            del col, a, b; gc.collect()
    if MODE == 'SMOKE':
        log("STATUS = TEST24_SMOKE_PASSED | now set MODE = 'FULL'"); return
    if all(part_done(c) for c in CONDITIONS):
        res = {c: read_json(OUT / c / 'summary.json')['results'] for c in CONDITIONS}
        log('\nCASIA v1, TruFor (public weights), pooled F1 @0.5 | macro F1 @0.5 | AP | detection AUC')
        for c in CONDITIONS:
            r = res[c]
            log(f"  {c:9s} {r['pooled_f1_0.5']:.3f} | {r['macro_f1_0.5']:.3f} | {r['macro_AP']:.3f} | {r['detection_AUC']:.3f}")
        E.atomic_json(OUT / 'summary.json', {'status': 'TEST24_FULL_PASSED',
                                             'results': {c: {k: res[c][k] for k in ('pooled_f1_0.5', 'macro_f1_0.5', 'macro_AP',
                                                                                    'detection_AUC', 'zero_overlap')}
                                                         for c in CONDITIONS}})
        log('STATUS = TEST24_FULL_PASSED | send reports\\test24_FULL_run_log.txt')


def main():
    require(MODE in ('SMOKE', 'FULL'), "MODE must be 'SMOKE' or 'FULL'")
    (HERE / 'reports').mkdir(exist_ok=True)
    log = Logger(HERE / 'reports' / f'test24_{MODE}_run_log.txt')
    log('=' * 70); log('STAGE24 TruFor on CASIA v1 |', MODE, '|', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    log('Python', sys.version.split()[0], '|', sys.executable)
    try:
        run(log)
    except BaseException as error:
        log('STATUS = TEST24_FAILED |', error); log(traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
