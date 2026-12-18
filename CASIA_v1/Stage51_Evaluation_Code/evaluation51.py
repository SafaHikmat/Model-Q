"""Fixed-threshold metrics and explicit split-specific byte access for stage51.

No training, threshold sweep or checkpoint selection functions in this module.
"""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import json
import threading
import numpy as np
import native_inputs45 as native
import common49 as common
import f1_tools_512 as tools


def exact_split_path(root, relative, permitted_split):
    native.require(permitted_split in ('validation', 'test'), 'Only declared evaluation splits allowed')
    native.require(isinstance(relative, str) and '\\' not in relative and ':' not in relative,
                   'Invalid evaluation relative path')
    parts = relative.split('/')
    native.require(len(parts) == 3 and parts[0] == permitted_split and parts[1] in ('Au', 'Tp', 'GT_binary') and
                   all(p not in ('', '.', '..') for p in parts), 'Wrong split or unsafe pixel path')
    root = Path(root).resolve()
    target = root.joinpath(*parts).resolve()
    native.require(target.is_relative_to(root) and target.relative_to(root).parts == tuple(parts),
                   'Pixel path escapes its exact manifest identity')
    return target


def evaluation_inventory(frozen, materialized, geometry, checksums, processed, split):
    native.require(split in ('validation', 'test'), 'Train cannot enter evaluation inventory')
    # This validates identities/counts/checksums of all frozen metadata without
    # opening image bytes. The old routine deliberately excludes Test pixels.
    _, counts = native.load_inventory(frozen, materialized, geometry, checksums)
    geo = {native.identity(r): r for r in geometry}
    receipt = {r['path']: r for r in checksums}
    frozen_map = {native.identity(r): r for r in frozen}
    processed_map = {native.identity(r): r for r in processed}
    native.require(len(processed_map) == len(processed) == 12385 and set(processed_map) == set(frozen_map),
                   'Processed512 identity inventory changed')
    rows = []
    for r in materialized:
        if r['split'] != split:
            continue  # No resolving/stat of pixel paths from other splits.
        key = native.identity(r); g = geo[key]; q = processed_map[key]
        native.require(q['split'] == split and q['tamper_type'] == r['tamper_type'], 'Native/512 split mismatch')
        w, h = int(r['original_width']), int(r['original_height'])
        native.require(w > 0 and h > 0 and (w, h) == (int(g['original_width']), int(g['original_height'])),
                       'Original image dimensions differ from pinned geometry')
        native.require(g['status'] == 'PASSED' and g['processed_shape_ok'] == 'True' and
                       g['image_pixel_match'] == 'True', 'Original/512 geometry was not verified')
        if r['class'] == 'Tp':
            native.require(g['gt_pixel_match'] == g['binary_pixel_match'] == 'True', 'Unverified GT geometry')
        expected_image = f"{split}/{r['class']}/{Path(r['filename']).stem}.png"
        expected_masks = (f"{split}/GT_binary/{Path(r['filename']).stem}.png",
                          f"{split}/GT_binary/{Path(r['filename']).stem}_gt.png")
        native.require(q['image_path'] == expected_image and
                       (q['mask_path'] in expected_masks if r['mask_path'] else not q['mask_path']),
                       'Unexpected processed512 pixel identity')
        rows.append({**r, 'original_width': w, 'original_height': h,
                     'native_grid_tiles': len(native.boxes(w, h)), '_geometry': g, '_processed': q,
                     '_image_sha256': receipt[r['image_path']]['output_sha256'],
                     '_mask_sha256': receipt[r['mask_path']]['output_sha256'] if r['mask_path'] else ''})
    expected = native.EXPECTED[split]
    native.require(dict(Counter(r['tamper_type'] for r in rows)) == expected, 'Wrong evaluation split counts')
    return sorted(rows, key=lambda r: (r['class'], r['filename']))


class SplitReadAudit:
    """Only byte reads through this class are counted, not the whole process."""
    def __init__(self, rows, native_root, processed_root, folder, permitted_split):
        self.split = permitted_split; self.allowed = {}; self.counts = Counter(); self.blocked = []
        self.lock = threading.RLock(); self.pixel_bytes = 0; self.events = 0
        native.require(bool(rows) and all(r['split'] == permitted_split for r in rows), 'Audit split mismatch')
        for row in rows:
            for representation, root, r, digest in (
                    ('native', native_root, row, row['_image_sha256']),
                    ('processed512', processed_root, row['_processed'], None)):
                pairs = [(r['image_path'], 'image', digest)]
                if r['mask_path']:
                    pairs.append((r['mask_path'], 'mask', row['_mask_sha256'] if representation == 'native' else None))
                for rel, kind, expected in pairs:
                    path = exact_split_path(root, rel, permitted_split)
                    native.require(path not in self.allowed, 'Aliased/repeated evaluation pixel path')
                    self.allowed[path] = (representation, kind, expected)
        self.stream = (Path(folder) / 'image_mask_reads.csv').open('w', encoding='utf-8-sig', newline='')
        self.writer = csv.DictWriter(self.stream, fieldnames=('path', 'split', 'representation', 'kind',
                                                              'bytes_read', 'sha256', 'decoded', 'error'))
        self.writer.writeheader()

    def decode(self, path, flag, cv2):
        path = Path(path).resolve()
        with self.lock:
            if path not in self.allowed:
                self.blocked.append(str(path)); raise RuntimeError('Blocked unlisted evaluation pixel read')
            representation, kind, expected = self.allowed[path]
            self.counts[(representation, kind, 'attempts')] += 1
        event = dict(path=str(path), split=self.split, representation=representation, kind=kind,
                     bytes_read=0, sha256='', decoded=False, error='')
        try:
            blob = path.read_bytes(); digest = hashlib.sha256(blob).hexdigest()
            event.update(bytes_read=len(blob), sha256=digest)
            with self.lock: self.pixel_bytes += len(blob)
            native.require(expected is None or expected == digest, 'Original pixel file checksum changed')
            array = cv2.imdecode(np.frombuffer(blob, np.uint8), flag)
            native.require(array is not None and array.dtype == np.uint8, 'Cannot decode evaluation uint8 pixels')
            event['decoded'] = True
            with self.lock: self.counts[(representation, kind, 'successes')] += 1
            return array
        except BaseException as error:
            event['error'] = str(error); raise
        finally:
            with self.lock:
                self.writer.writerow(event); self.events += 1
                if self.events % 100 == 0: self.stream.flush()

    def summary(self):
        with self.lock:
            return {'scope': 'image/mask byte reads issued through this program exact split allowlist; not process-wide monitoring',
                    'permitted_pixel_split': self.split, 'pixel_bytes_read': self.pixel_bytes,
                    'Test_pixel_bytes_read': self.pixel_bytes if self.split == 'test' else 0,
                    'Train_pixel_bytes_read': 0, 'other_split_paths_allowed': 0,
                    'allowed_paths': len(self.allowed), 'blocked_requests': list(self.blocked),
                    'counts': [dict(representation=k[0], kind=k[1], event=k[2], count=v)
                               for k, v in sorted(self.counts.items())]}

    def close(self): self.stream.close()


class EvaluationDataset:
    def __init__(self, rows, audit, native_root, processed_root, reconstruction, cv2):
        self.rows = rows; self.audit = audit; self.native_root = native_root
        self.processed_root = processed_root; self.reconstruction = reconstruction; self.cv2 = cv2
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        row = self.rows[i]; cv = self.cv2; split = self.audit.split
        native.require(row['split'] == split, 'Evaluation row split changed')
        h, w = row['original_height'], row['original_width']
        bgr = self.audit.decode(exact_split_path(self.native_root, row['image_path'], split), cv.IMREAD_COLOR, cv)
        native.require(bgr.shape == (h, w, 3), 'Original image size changed')
        gt = np.zeros((h, w), np.uint8)
        if row['mask_path']:
            gt = self.audit.decode(exact_split_path(self.native_root, row['mask_path'], split), cv.IMREAD_UNCHANGED, cv)
            native.require(gt.shape == (h, w) and np.isin(gt, (0, 255)).all() and gt.any(), 'Original GT invalid')
        # Native-only models do not decode the processed512 files.
        return row, np.ascontiguousarray(bgr[:, :, ::-1]), gt

    def resized(self, i):
        row, rgb, gt = self[i]; cv = self.cv2; q = row['_processed']; split = self.audit.split
        image = self.audit.decode(exact_split_path(self.processed_root, q['image_path'], split), cv.IMREAD_COLOR, cv)
        native.require(np.array_equal(image, self.reconstruction(rgb[:, :, ::-1], row['_geometry'], False, cv)),
                       'Processed512 image differs from native reconstruction')
        if q['mask_path']:
            mask = self.audit.decode(exact_split_path(self.processed_root, q['mask_path'], split), cv.IMREAD_UNCHANGED, cv)
            native.require(np.array_equal(mask, self.reconstruction(gt, row['_geometry'], True, cv)),
                           'Processed512 GT differs from original reconstruction')
        g = row['_geometry']; top, left = int(g['pad_top']), int(g['pad_left'])
        rh, rw = int(g['resized_height']), int(g['resized_width'])
        valid = np.zeros((512, 512), np.uint8); valid[top:top+rh, left:left+rw] = 1
        native.require(int(valid.sum()) == rh * rw, 'Invalid processed512 valid mask')
        return row, np.ascontiguousarray(image[:, :, ::-1]), valid, gt


class ResizedView:
    def __init__(self, dataset): self.dataset = dataset
    def __len__(self): return len(self.dataset)
    def __getitem__(self, i): return self.dataset.resized(i)


def binary_counts(probability, truth, threshold):
    native.require(probability.shape == truth.shape and probability.ndim == 2 and
                   np.isfinite(probability).all() and 0 <= float(threshold) < 1,
                   'Invalid fixed-threshold pixels')
    predicted = probability >= float(threshold)
    truth = truth.astype(bool)
    return np.asarray([np.count_nonzero(predicted & truth), np.count_nonzero(predicted & ~truth),
                       np.count_nonzero(~predicted & truth)], dtype=np.int64)


def localization_summary(counts, labels):
    a = np.asarray(counts, dtype=np.int64); selected = np.asarray(labels) == 1; a = a[selected]
    if len(a) == 0: return None
    tp, fp, fn = a.T; gt = tp + fn; pred = tp + fp
    native.require((gt > 0).all(), 'Tampered original GT must not be empty')
    f1 = 2 * tp / np.maximum(gt + pred, 1); iou = tp / np.maximum(tp + fp + fn, 1)
    return {'images': len(a), 'macro_f1': float(f1.mean()), 'macro_iou': float(iou.mean()),
            'micro_f1': float(2 * tp.sum() / max(1, int(2 * tp.sum() + fp.sum() + fn.sum()))),
            'micro_precision': float(tp.sum() / max(1, int(tp.sum() + fp.sum()))),
            'micro_recall': float(tp.sum() / max(1, int(tp.sum() + fn.sum()))),
            'zero_overlap': int((tp == 0).sum()), 'empty_prediction': int((pred == 0).sum()),
            'nonempty_zero_overlap': int(((tp == 0) & (pred > 0)).sum()),
            'F1_ge0_90': int((f1 >= .9).sum()), 'F1_ge0_80': int((f1 >= .8).sum()),
            'F1_ge0_50': int((f1 >= .5).sum())}


def fixed_summary(arrays, threshold, rows):
    lab = arrays['labels']; positive = lab == 1; au = lab == 0
    n = len(lab); native.require(n == len(rows) and positive.any() and au.any(), 'Evaluation must contain both classes')
    direct = arrays['counts_frozen']; fixed = arrays['counts_fixed0_5']
    total = arrays['original_pixel_count']; gt = arrays['GT_pixels']
    native.require(direct.shape == fixed.shape == (n, 3) and (direct >= 0).all() and (fixed >= 0).all() and
                   np.array_equal(total, np.asarray([r['original_width'] * r['original_height'] for r in rows])) and
                   np.array_equal(gt, arrays['pos_hist'].astype(np.int64).sum(1)) and
                   np.array_equal(total, (arrays['pos_hist'].astype(np.int64) + arrays['neg_hist']).sum(1)) and
                   np.array_equal(direct[:, 0] + direct[:, 2], gt) and
                   np.array_equal(fixed[:, 0] + fixed[:, 2], gt) and
                   (direct[:, 0] + direct[:, 1] <= total).all() and
                   (fixed[:, 0] + fixed[:, 1] <= total).all() and
                   (gt[au] == 0).all() and (gt[positive] > 0).all(), 'Direct pixel count identity failed')
    result = localization_summary(direct, lab)
    result['macro_f1_fixed0_5'] = localization_summary(fixed, lab)['macro_f1']
    ap = arrays['exact_pixel_AP'][positive]
    native.require(np.isfinite(ap).all() and ((ap >= 0) & (ap <= 1)).all(), 'Invalid exact pixel AP')
    result['macro_pixel_AP_exact'] = float(ap.mean())
    fp = direct[:, 1]; pred = direct[:, 0] + fp
    result.update(pixel_threshold=float(threshold), pixel_threshold_tuned_on_this_split=False,
                  pixel_count_rule='direct float32 probability >= frozen threshold; histogram provided as supplemental archive',
                  Au_images=int(au.sum()), Tp_images=int(positive.sum()),
                  Au_pixel_FP_rate=float(fp[au].sum() / total[au].sum()),
                  Au_any_mask_images=int((pred[au] > 0).sum()),
                  Au_any_mask_rate=float((pred[au] > 0).mean()),
                  Au_FP_exceeds_Validation_selection_cap=bool(fp[au].sum() / total[au].sum() > .01))
    prob = arrays['detection_probability']; predicted = prob >= .5
    tp = int((positive & predicted).sum()); dfp = int((au & predicted).sum())
    fn = int((positive & ~predicted).sum()); tn = int((au & ~predicted).sum())
    result['detection'] = {'AUC': tools.auc_score(prob, lab),
                           'AP': tools.exact_average_precision(prob, positive),
                           'threshold': .5, 'threshold_tuned_on_this_split': False,
                           'F1': 2 * tp / max(1, 2 * tp + dfp + fn),
                           'accuracy': (tp + tn) / n,
                           'balanced_accuracy': .5 * (tp / max(1, tp + fn) + tn / max(1, tn + dfp)),
                           'TP': tp, 'FP': dfp, 'FN': fn, 'TN': tn}
    groups = {'Copy-Move': np.asarray([r['tamper_type'] == 'Copy-Move' for r in rows]),
              'Splicing': np.asarray([r['tamper_type'] == 'Splicing' for r in rows]),
              'small_GT_le1pct': positive & (gt / total <= .01),
              'larger_GT_gt1pct': positive & (gt / total > .01)}
    result['subgroups'] = {}
    for name, selected in groups.items():
        selected &= positive
        value = localization_summary(direct[selected], np.ones(int(selected.sum()), np.int8))
        if value is not None: value['macro_pixel_AP_exact'] = float(arrays['exact_pixel_AP'][selected].mean())
        result['subgroups'][name] = value
    return result


def verify_validation_reproduction(arrays, frozen_record, tolerance=5e-4):
    expected = common.align_arrays(common.load_arrays(Path(frozen_record['common49_case_folder']) /
                                                      'common_native_histograms.npz'), arrays['filenames'])
    for name in ('labels',):
        native.require(np.array_equal(arrays[name], expected[name]), 'Verification labels changed')
    native.require(np.array_equal(arrays['GT_pixels'], expected['pos_hist'].astype(np.int64).sum(1)) and
                   np.array_equal(arrays['original_pixel_count'],
                                  (expected['pos_hist'].astype(np.int64) + expected['neg_hist']).sum(1)),
                   'Verification original GT/coverage changed')
    metrics = common.threshold_metrics(expected, frozen_record['pixel_threshold'])
    actual = localization_summary(arrays['counts_frozen'], arrays['labels'])
    au = arrays['labels'] == 0
    fp = arrays['counts_frozen'][au, 1].sum() / arrays['original_pixel_count'][au].sum()
    det_error = float(np.max(np.abs(arrays['detection_probability'] - expected['detection_probability'])))
    errors = {'macro_f1': abs(actual['macro_f1'] - metrics['macro_f1']),
              'Au_pixel_FP_rate': abs(float(fp) - metrics['au_pixel_fp_rate']),
              'detection_max_probability': det_error}
    native.require(errors['macro_f1'] <= tolerance and errors['Au_pixel_FP_rate'] <= tolerance and det_error <= 1e-3,
                   'Validation frozen inference regression failed: ' + json.dumps(errors))
    return {'passed': True, 'errors': errors, 'pixel_metric_tolerance': tolerance,
            'detection_probability_tolerance': 1e-3,
            'note': 'direct frozen-threshold counts checked against saved1000-bin Validation archive; AP for subset is computed anew, not recoverable exactly from archive'}


def per_image_rows(arrays, rows):
    out = []
    for i, row in enumerate(rows):
        tp, fp, fn = map(int, arrays['counts_frozen'][i]); gt = tp + fn
        out.append({'filename': row['filename'], 'class': row['class'], 'tamper_type': row['tamper_type'],
                    'original_width': row['original_width'], 'original_height': row['original_height'],
                    'canonical_ids': row.get('canonical_ids', ''), 'community': row.get('community', ''),
                    'GT_pixels': gt, 'GT_fraction': gt / arrays['original_pixel_count'][i],
                    'TP': tp, 'FP': fp, 'FN': fn,
                    'F1': 2 * tp / max(1, 2 * tp + fp + fn) if gt else None,
                    'IoU': tp / max(1, tp + fp + fn) if gt else None,
                    'exact_pixel_AP': float(arrays['exact_pixel_AP'][i]) if gt else None,
                    'zero_overlap': bool(gt and tp == 0), 'empty_prediction': bool(tp + fp == 0),
                    'detection_probability': float(arrays['detection_probability'][i]),
                    'native_grid_tiles': row['native_grid_tiles']})
    return out
