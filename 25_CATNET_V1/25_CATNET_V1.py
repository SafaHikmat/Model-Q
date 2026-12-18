"""Stage25 - CAT-Net v2 (public weights, IJCV 2022) on CASIA v1.0, with the same images, masks and metric code as our model.
Run in Python IDLE with F5. Test only: no training, no threshold is chosen, no weights change.

Why: a second published method under one protocol. CAT-Net's training lists (CAT-Net-main\\Splicing\\data) use CASIA v2,
IMD2020, FantasticReality, tampCOCO and compRAISE, and contain no CASIA v1 file name, so CAT-Net is tested ONLY on CASIA v1.0.

Fixed BEFORE running (predeclared; the result is reported whatever it is):
  model      CAT-Net full v2   CAT-Net-main\\trained weight\\CAT_full_v2.pth.tar   (their config experiments\\CAT_full.yaml)
  images     stage60 inventory (Au 800 + Copy-Move 459 + Splicing 461), stage60 read_pair for the masks
  input      exactly as CAT-Net's own test code (AbstractDataset._create_tensor, crop_size=None, grid_crop=True,
             blocks RGB + DCTvol + qtable, DCT_channels=1): PIL RGB (x-127.5)/127.5, padded to a multiple of 8 with 127.5;
             Y-channel quantised DCT coefficients and Y quantisation table read from the JPEG FILE (jpeglib instead of
             jpegio: identical numbers, checked on 18 JPEGs), DCT volume T=20. A non-JPEG file is first saved as JPEG
             quality 100, 4:4:4, as their dataset_arbitrary.py does.
  output     as CAT-Net's own validate(): output upsampled bilinearly to the padded size, cropped to the image;
             tamper logit = out[1] - out[0] (softmax(out)[1] = sigmoid of this).
             CAT-Net has no detection head: detection logit = maximum of the tamper logit map (stated in the paper).
  metrics    stage67 Collector + evaluate (the same code as our model and TruFor), all thresholds 0.5.
  conditions original : original CASIA v1 files
             Q100_420 : same JPEG 100 4:2:0 re-encoding as stage20b (OpenCV), then read back from the JPEG file
             Q100_444 : same JPEG 100 4:4:4 re-encoding as stage20b (OpenCV), then read back from the JPEG file
Order: MODE = 'SMOKE' (16 images) -> MODE = 'FULL' (1720 images x 3 conditions).
Run it ONLY when nothing else uses the GPU (after the control run has finished).
Packages (once, in the IDLE Shell; already done if that line printed 0):
    import subprocess, sys; subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-deps', 'timm', 'yacs', 'pyyaml', 'jpeglib', 'torch-dct', 'tqdm'])
Put this file in  C:\\Users\\ASUS\\OneDrive\\Pictures\\IMD2020بري فاينل\\25_CATNET_V1\\25_CATNET_V1.py
Output (inside this folder): reports\\test25_FULL\\<condition>\\histograms.npz + summary.json, reports\\test25_FULL_run_log.txt
"""
from collections import Counter
from datetime import datetime
from pathlib import Path
import gc
import importlib.util
import os
import sys
import tempfile
import time
import traceback
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BASE = HERE.parent

# ======================= SETTINGS
MODE = 'FULL'      # 'SMOKE' -> 'FULL'
# =======================

CATNET = BASE / 'CAT-Net-main'
WEIGHTS = CATNET / 'trained weight' / 'CAT_full_v2.pth.tar'
CONDITIONS = ('original', 'Q100_420', 'Q100_444')
THR = {'threshold_primary': 0.5, 'threshold_low_miss': 0.5, 'block32_threshold': 0.5, 'detection_threshold': 0.5}
TMP_JPG = Path(tempfile.gettempdir()) / f'catnet25_{os.getpid()}.jpg'     # ASCII path for the JPEG reader


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    return m


S20B = module_at('stage20b_for25', BASE / '20_V1_JPEG' / '20b_V1_Q100_444.py')   # its main() is not run
S15, S67, E, T03 = S20B.S15, S20B.S67, S20B.E, S20B.T03
require, read_json = E.require, S20B.read_json
OUT = HERE / 'reports' / 'test25_FULL'


class Logger:
    def __init__(self, path):
        self.path = path

    def __call__(self, *parts):
        line = ' '.join(str(p) for p in parts)
        print(line)
        with self.path.open('a', encoding='utf-8') as fh:
            fh.write(line + '\n')


def load_catnet(torch, log):
    for pkg in ('yacs', 'yaml', 'jpeglib', 'torch_dct'):
        require(importlib.util.find_spec(pkg) is not None,
                f'Package {pkg} is missing. In the IDLE Shell run once:  import subprocess, sys; '
                "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-deps', 'timm', 'yacs', 'pyyaml', "
                "'jpeglib', 'torch-dct', 'tqdm'])")
    require(WEIGHTS.is_file(), 'CAT-Net weights not found: ' + str(WEIGHTS))
    loaded = sys.modules.get('lib')
    require(loaded is None or str(CATNET) in str(getattr(loaded, '__file__', '')),
            'Another module called "lib" is already loaded; restart IDLE and run again')
    sys.path.insert(0, str(CATNET))
    from lib.config import config as cfg                               # CAT-Net's own config
    from lib.models import network_CAT                                 # CAT-Net's own model
    cfg.defrost(); cfg.merge_from_file(str(CATNET / 'experiments' / 'CAT_full.yaml'))
    cfg.MODEL.PRETRAINED_RGB = ''; cfg.MODEL.PRETRAINED_DCT = ''       # training-only files; all weights come from v2
    cfg.TEST.MODEL_FILE = str(WEIGHTS); cfg.freeze()
    torch.backends.cudnn.benchmark = cfg.CUDNN.BENCHMARK               # same settings as tools/infer.py
    torch.backends.cudnn.deterministic = cfg.CUDNN.DETERMINISTIC
    torch.backends.cudnn.enabled = cfg.CUDNN.ENABLED
    require(torch.cuda.is_available(), 'CUDA GPU not available')
    device = 'cuda:0'
    model = network_CAT.get_seg_model(cfg)
    checkpoint = torch.load(str(WEIGHTS), map_location=torch.device(device), weights_only=False)
    model.load_state_dict(checkpoint['state_dict'])                    # strict: every key must match
    model = model.to(device).eval()
    log('CAT-Net loaded:', WEIGHTS.name, '| SHA256', E.sha256(WEIGHTS)[:16], '| epoch', checkpoint.get('epoch'),
        '| params', f'{sum(p.numel() for p in model.parameters()):,}')
    return model, device


def jpeg_input(jpg_path, torch):
    """CAT-Net AbstractDataset._create_tensor for crop_size=None, grid_crop=True, blocks (RGB, DCTvol, qtable), DCT_channels=1."""
    import jpeglib
    from PIL import Image
    rgb = np.array(Image.open(jpg_path).convert('RGB'))
    h, w = rgb.shape[:2]
    jp = jpeglib.read_dct(str(jpg_path))
    Y = np.asarray(jp.Y)
    coef = Y.transpose(0, 2, 1, 3).reshape(Y.shape[0] * 8, Y.shape[1] * 8).astype(np.float64)   # = jpegio coef_arrays[0]
    qt = np.asarray(jp.qt[int(np.asarray(jp.quant_tbl_no)[0])], np.float64)                     # = jpegio quant_tables[Y]
    ch, cw = -(-h // 8) * 8, -(-w // 8) * 8
    img = rgb.astype(np.float64)
    if h < ch or w < cw:
        t = np.full((max(h, ch), max(w, cw), 3), 127.5); t[:h, :w] = img; img = t
        mh, mw = max(ch, coef.shape[0]), max(cw, coef.shape[1])
        t = np.full((mh, mw), 0.0); t[:coef.shape[0], :coef.shape[1]] = coef; coef = t
    img = img[:ch, :cw]; coef = coef[:ch, :cw]
    t_coef = torch.tensor(coef[None], dtype=torch.float)
    t_rgb = (torch.tensor(img.transpose(2, 0, 1), dtype=torch.float) - 127.5) / 127.5
    T = 20
    vol = torch.zeros(size=(T + 1, ch, cw))
    vol[0] += (t_coef == 0).float().squeeze()
    for i in range(1, T):
        vol[i] += (t_coef == i).float().squeeze()
        vol[i] += (t_coef == -i).float().squeeze()
    vol[T] += (t_coef >= T).float().squeeze()
    vol[T] += (t_coef <= -T).float().squeeze()
    x = torch.cat([t_rgb, vol]).unsqueeze(0)
    q = torch.tensor(qt[None], dtype=torch.float).unsqueeze(0)
    return x, q, rgb


def infer(model, jpg_path, device, torch):
    from torch.nn import functional as F
    x, q, rgb = jpeg_input(jpg_path, torch)
    with torch.no_grad():
        out = model(x.to(device), q.to(device))
        out = F.interpolate(out, size=x.shape[-2:], mode='bilinear', align_corners=False)   # as validate()
    out = out[0].float()
    h, w = rgb.shape[:2]
    logit = (out[1] - out[0])[:h, :w].cpu().numpy().astype(np.float32)
    return logit, float(logit.max()), rgb


def write_input(row, condition, rgb_cv, cv2):
    """Write the JPEG that CAT-Net reads to TMP_JPG."""
    from PIL import Image
    if condition == 'original':
        blob = row['image_file'].read_bytes()
        TMP_JPG.write_bytes(blob)
        with Image.open(TMP_JPG) as im:
            fmt = im.format
        if fmt != 'JPEG':                                                  # as their dataset_arbitrary.py
            Image.open(row['image_file']).convert('RGB').save(TMP_JPG, quality=100, subsampling=0)
        return fmt
    factor = {'420': cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420, '444': cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444}[condition[-3:]]
    ok, buf = cv2.imencode('.jpg', cv2.cvtColor(rgb_cv, cv2.COLOR_RGB2BGR),
                           [int(cv2.IMWRITE_JPEG_QUALITY), 100, int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR), int(factor)])
    require(ok, 'JPEG encoding failed')
    TMP_JPG.write_bytes(buf.tobytes())
    return 'JPEG'


def part_done(c):
    f = OUT / c / 'summary.json'
    return f.is_file() and read_json(f).get('status') == 'PART_PASSED'


def run(log):
    root = OUT if MODE == 'FULL' else HERE / 'reports' / datetime.now().strftime('test25_SMOKE_%Y%m%d_%H%M%S')
    todo = [c for c in CONDITIONS if MODE == 'SMOKE' or not part_done(c)]
    for c in CONDITIONS:
        if c not in todo:
            log(f'Condition {c}: already passed - skipped (one run only)')
    if todo:
        import cv2, torch
        require(hasattr(cv2, 'IMWRITE_JPEG_SAMPLING_FACTOR'), 'This OpenCV has no IMWRITE_JPEG_SAMPLING_FACTOR')
        log('torch', torch.__version__, '| OpenCV', cv2.__version__, '| temp JPEG', TMP_JPG)
        srm, recipe, tools = T03.load_casia_modules()                  # only for the shared metric tools
        model, device = load_catnet(torch, log)
        s60 = module_at('stage60_for25', S15.STAGE60)
        e52 = module_at('ens52_for25', s60.CODE_DIR / '52_ensemble_tta.py')
        rows, excluded = s60.build_inventory(e52.native)
        if MODE == 'SMOKE':
            rows = s60.select_smoke(rows)
        log(f'CASIA v1 images: {len(rows)} {dict(Counter(r["tamper_type"] for r in rows))} | excluded {len(excluded)}')
        for c in todo:
            folder = root / c; folder.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter(); log('=' * 60, f'\nCONDITION {c} | {MODE}')
            col = S67.Collector(tools); notes = []; formats = Counter(); decode_diff = []
            for i, row in enumerate(rows):
                rgb_cv, gt = s60.read_pair(row, cv2, e52.native, notes)
                formats[write_input(row, c, rgb_cv, cv2)] += 1
                lg, dt, rgb = infer(model, TMP_JPG, device, torch)
                require(rgb.shape == rgb_cv.shape and lg.shape == gt.shape, 'Image/mask size mismatch: ' + row['filename'])
                decode_diff.append(float(np.abs(rgb.astype(np.int16) - rgb_cv.astype(np.int16)).mean()))
                col.add(row['filename'], row['filename'], row['tamper_type'] if row['class'] == 'Tp' else '',
                        int(row['class'] == 'Tp'), lg, dt, gt > 0)
                if i == 0 or (i + 1) % 100 == 0 or i + 1 == len(rows):
                    el = (time.perf_counter() - t0) / 60
                    log(f'  {c} {i + 1}/{len(rows)} | {el:.1f} min | about {el / (i + 1) * (len(rows) - i - 1):.0f} min left')
                if (i + 1) % 100 == 0:
                    gc.collect(); torch.cuda.empty_cache()
            TMP_JPG.unlink(missing_ok=True)
            a, b = col.arrays(); np.savez_compressed(folder / 'histograms.npz', **a)
            r = S67.evaluate(a, b, THR, clustered=False)
            summary = {'status': 'PART_PASSED' if MODE == 'FULL' else 'PART_SMOKE_PASSED', 'condition': c, 'mode': MODE,
                       'model': 'CAT-Net full v2 (CAT_full_v2.pth.tar)', 'weights_sha256': E.sha256(WEIGHTS),
                       'detection_score': 'max of tamper logit map (CAT-Net has no detection head)',
                       'results': r, 'thresholds': THR, 'mask_notes': len(notes), 'input_formats': dict(formats),
                       'pil_vs_opencv_mean_abs_diff': float(np.mean(decode_diff)),
                       'minutes': (time.perf_counter() - t0) / 60, 'opencv': cv2.__version__, 'torch': torch.__version__,
                       'program_sha256': E.sha256(Path(__file__)), 'thresholds_chosen_here': False}
            E.atomic_json(folder / 'summary.json', summary)
            log(f"{c}: pooled@.5 {r['pooled_f1_0.5']:.4f} | macro@.5 {r['macro_f1_0.5']:.4f} | AP {r['macro_AP']:.4f} | "
                f"AUC {r['detection_AUC']:.4f} | zero {r['zero_overlap']}/{r['tampered_images']}")
            log(f'   input formats {dict(formats)} | PIL vs OpenCV decoding: mean absolute pixel difference {np.mean(decode_diff):.3f}')
            for k, v in r.get('per_type', {}).items():
                log(f"   {k}: macro F1@.5 {v['macro_f1_primary']:.4f} | pooled@.5 {v['pooled_f1_0.5']:.4f} | n {v['images']}")
            log(f'CONDITION {c} {summary["status"]} | {summary["minutes"]:.0f} min')
            del col, a, b; gc.collect()
    if MODE == 'SMOKE':
        log("STATUS = TEST25_SMOKE_PASSED | now set MODE = 'FULL'"); return
    if all(part_done(c) for c in CONDITIONS):
        res = {c: read_json(OUT / c / 'summary.json')['results'] for c in CONDITIONS}
        log('\nCASIA v1, CAT-Net v2 (public weights), pooled F1 @0.5 | macro F1 @0.5 | AP | detection AUC')
        for c in CONDITIONS:
            r = res[c]
            log(f"  {c:9s} {r['pooled_f1_0.5']:.3f} | {r['macro_f1_0.5']:.3f} | {r['macro_AP']:.3f} | {r['detection_AUC']:.3f}")
        E.atomic_json(OUT / 'summary.json', {'status': 'TEST25_FULL_PASSED',
                                             'results': {c: {k: res[c][k] for k in ('pooled_f1_0.5', 'macro_f1_0.5', 'macro_AP',
                                                                                    'detection_AUC', 'zero_overlap')}
                                                         for c in CONDITIONS}})
        log('STATUS = TEST25_FULL_PASSED | send reports\\test25_FULL_run_log.txt')


def main():
    require(MODE in ('SMOKE', 'FULL'), "MODE must be 'SMOKE' or 'FULL'")
    (HERE / 'reports').mkdir(exist_ok=True)
    log = Logger(HERE / 'reports' / f'test25_{MODE}_run_log.txt')
    log('=' * 70); log('STAGE25 CAT-Net v2 on CASIA v1 |', MODE, '|', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    log('Python', sys.version.split()[0], '|', sys.executable)
    try:
        run(log)
    except BaseException as error:
        log('STATUS = TEST25_FAILED |', error); log(traceback.format_exc())
        raise
    finally:
        TMP_JPG.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
