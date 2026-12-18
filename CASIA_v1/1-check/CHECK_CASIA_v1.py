"""IDLE/F5: CASIA v1.0 - read-only inventory (Pham et al. 2019 release: 'CASIA 1.0 dataset' + 'CASIA 1.0 groundtruth').

Nothing is changed, moved or deleted. It reads file names, image sizes and mask values, and writes a
report folder next to this script. The folder layout is discovered, not assumed:
  - every sub-folder is listed with its file counts (folder_tree)
  - images are classified by name: Au_* = authentic, Sp_* / Tp_* = tampered
  - masks are the image files under the ground-truth folder
  - each tampered image is matched to a mask by name (ignoring a trailing _gt / _mask), and this is
    reported SEPARATELY for every tampered folder (the release has an original and a modified copy).
"""
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import csv
import json
import re

import cv2
import numpy as np

# ======================= SETTINGS
CASIA1_ROOT = Path(r'D:\dataset\CASIA v1')
DATASET_DIR = 'CASIA 1.0 dataset'          # images (inside CASIA1_ROOT)
GT_DIR = 'CASIA 1.0 groundtruth'           # masks  (inside CASIA1_ROOT)
READ_PIXELS = True
# =======================

HERE = Path(__file__).resolve().parent
IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'}


def imread(path, flag):
    raw = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(raw, flag) if raw.size else None


def key_of(stem):
    return re.sub(r'(_gt|_mask)$', '', stem, flags=re.I).lower()


def kind_of(name):
    n = name.lower()
    if n.startswith('au_'): return 'authentic'
    if n.startswith('sp_') or n.startswith('tp_'): return 'tampered'
    return 'other'


def tamper_type(name):
    n = name.lower()
    if n.startswith('sp_d'): return 'Sp_D (different images)'
    if n.startswith('sp_s'): return 'Sp_S (same image / copy-move)'
    return 'other'


def main():
    data_root, gt_root = CASIA1_ROOT / DATASET_DIR, CASIA1_ROOT / GT_DIR
    for p in (data_root, gt_root):
        if not p.is_dir(): raise SystemExit(f'Folder not found: {p}  (check the SETTINGS at the top)')
    out = HERE / 'reports' / datetime.now().strftime('casia1_check_%Y%m%d_%H%M%S'); out.mkdir(parents=True)

    files = [p for p in CASIA1_ROOT.rglob('*') if p.is_file()]
    tree = defaultdict(Counter)
    for p in files: tree[p.parent.relative_to(CASIA1_ROOT).as_posix()][p.suffix.lower() or '(none)'] += 1
    print(f'{len(files)} files under {CASIA1_ROOT}', flush=True)

    rows = []
    for p in files:
        if p.suffix.lower() not in IMAGE_EXT: continue
        is_gt = gt_root in p.parents
        rows.append({'relative_path': p.relative_to(CASIA1_ROOT).as_posix(), 'folder': p.parent.relative_to(CASIA1_ROOT).as_posix(),
                     'role': 'mask' if is_gt else kind_of(p.name), 'type': tamper_type(p.name), 'key': key_of(p.stem),
                     'ext': p.suffix.lower(), 'bytes': p.stat().st_size})

    masks = {}
    duplicate_mask_keys = []
    for r in rows:
        if r['role'] == 'mask':
            if r['key'] in masks: duplicate_mask_keys.append(r['relative_path'])
            masks[r['key']] = r

    problems = Counter()
    if READ_PIXELS:
        for i, r in enumerate(rows):
            img = imread(CASIA1_ROOT / r['relative_path'], cv2.IMREAD_UNCHANGED)
            if img is None: r['readable'] = False; problems['unreadable'] += 1; continue
            r['readable'] = True; r['height'], r['width'] = img.shape[:2]; r['channels'] = 1 if img.ndim == 2 else img.shape[2]
            if r['role'] == 'mask':
                g = img if img.ndim == 2 else img[:, :, 0]
                vals = np.unique(g)
                r['mask_unique_values'] = len(vals); r['mask_binary'] = bool(np.all(np.isin(vals, [0, 255])) or np.all(np.isin(vals, [0, 1])))
                r['mask_positive_fraction'] = float((g > (0 if vals.max() <= 1 else 127)).mean())
                if not r['mask_binary']: problems['mask_not_binary'] += 1
                if r['mask_positive_fraction'] == 0: problems['mask_empty'] += 1
            if (i + 1) % 300 == 0: print(f'{i+1}/{len(rows)} read', flush=True)

    # per tampered folder: how many images have a mask, and same size?
    per_folder = {}
    for folder in sorted({r['folder'] for r in rows if r['role'] == 'tampered'}):
        tp = [r for r in rows if r['folder'] == folder and r['role'] == 'tampered']
        matched = [r for r in tp if r['key'] in masks]
        size_diff = [r['relative_path'] for r in matched if READ_PIXELS and
                     (r.get('height'), r.get('width')) != (masks[r['key']].get('height'), masks[r['key']].get('width'))]
        per_folder[folder] = {'tampered_images': len(tp), 'with_mask': len(matched), 'without_mask': len(tp) - len(matched),
                              'mask_size_differs': len(size_diff), 'types': dict(Counter(r['type'] for r in tp)),
                              'examples_without_mask': [r['relative_path'] for r in tp if r['key'] not in masks][:15],
                              'examples_size_differs': size_diff[:10]}
    used = {r['key'] for r in rows if r['role'] == 'tampered'}
    masks_without_image = [m['relative_path'] for k, m in masks.items() if k not in used]

    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ('relative_path', 'folder', 'role', 'type', 'key'), k))
    with open(out / 'inventory.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    pos = [r['mask_positive_fraction'] for r in rows if 'mask_positive_fraction' in r]
    sizes = Counter(f"{r['width']}x{r['height']}" for r in rows if r['role'] != 'mask' and r.get('width'))
    summary = {
        'root': str(CASIA1_ROOT), 'files_total': len(files),
        'folder_tree': {k: dict(v) for k, v in sorted(tree.items())},
        'images_by_role': dict(Counter(r['role'] for r in rows)),
        'authentic_per_folder': dict(Counter(r['folder'] for r in rows if r['role'] == 'authentic')),
        'tampered_folders': per_folder,
        'masks_total': len(masks), 'duplicate_mask_names': len(duplicate_mask_keys),
        'masks_without_matching_image': len(masks_without_image), 'examples_masks_without_image': masks_without_image[:15],
        'examples_other_files': [r['relative_path'] for r in rows if r['role'] == 'other'][:15],
        'problems': dict(problems), 'most_common_image_sizes': sizes.most_common(8),
        'mask_tampered_fraction': {'min': min(pos), 'median': float(np.median(pos)), 'mean': float(np.mean(pos)), 'max': max(pos)} if pos else None,
        'read_pixels': READ_PIXELS, 'files_modified': 0}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: summary[k] for k in ('files_total', 'images_by_role', 'masks_total', 'problems')}, indent=1))
    for folder, s in per_folder.items():
        print(f"{folder}: tampered {s['tampered_images']} | with mask {s['with_mask']} | without {s['without_mask']} | size differs {s['mask_size_differs']}")
    print('STATUS = CASIA1_CHECK_DONE | send summary.json from', out, flush=True)


if __name__ == '__main__':
    main()
