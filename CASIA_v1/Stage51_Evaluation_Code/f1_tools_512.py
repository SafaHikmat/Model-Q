"""Helpers for the best-F1 training script (numpy + standard library only, so they can be tested without PyTorch).

Pixel metrics are computed from per-image histograms of the predicted tampering probability, split into
ground-truth positive and negative pixels inside the valid (non-padding) region. A pixel is predicted positive at
threshold index k when its bin index is >= k, i.e. probability >= k / BINS (up to float32 rounding at bin edges).
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math

import numpy as np

BINS = 1000


# ----------------------------------------------------------------------------- histograms
def histograms_for_image(probability, valid, ground_truth, bins=BINS):
    probability = np.asarray(probability, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    ground_truth = np.asarray(ground_truth, dtype=bool)
    if not (probability.shape == valid.shape == ground_truth.shape):
        raise ValueError('Probability, valid mask and ground truth must have the same shape')
    if not np.isfinite(probability).all():
        raise ValueError('Non-finite probability')
    if probability.min() < 0.0 or probability.max() > 1.0:
        raise ValueError('Probability outside [0, 1]')
    if (ground_truth & ~valid).any():
        raise ValueError('Ground truth outside the valid region')
    index = np.minimum((probability * bins).astype(np.int64), bins - 1)
    positive = np.bincount(index[valid & ground_truth], minlength=bins).astype(np.int64)
    negative = np.bincount(index[valid & ~ground_truth], minlength=bins).astype(np.int64)
    return positive, negative


def reverse_cumsum(a):
    return np.flip(np.cumsum(np.flip(a, axis=-1), axis=-1), axis=-1)


def average_ranks(values):
    values = np.asarray(values)
    order = np.argsort(values, kind='mergesort')
    sorted_values = values[order]
    starts = np.flatnonzero(np.concatenate(([True], sorted_values[1:] != sorted_values[:-1])))
    ends = np.append(starts[1:], len(values))
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.repeat((starts + 1 + ends) / 2.0, ends - starts)
    return ranks


def auc_score(scores, labels):
    """Tie-aware ROC AUC; label 1 is the positive class."""
    labels = np.asarray(labels).astype(int)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    ranks = average_ranks(scores)
    return float((ranks[labels == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def exact_average_precision(scores, ground_truth):
    """Exact tie-aware average precision of one image (same definition as scikit-learn's average_precision_score):
    thresholds at every distinct score, AP = sum((R_n - R_{n-1}) * P_n). Rank by logits to avoid sigmoid saturation."""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    truth = np.asarray(ground_truth, dtype=bool).ravel()
    if scores.shape != truth.shape:
        raise ValueError('Scores and ground truth must have the same size')
    positives = int(truth.sum())
    if positives == 0:
        raise ValueError('Average precision needs at least one positive pixel')
    order = np.argsort(-scores, kind='mergesort')
    ordered_scores, ordered_truth = scores[order], truth[order]
    true_positives = np.cumsum(ordered_truth)
    false_positives = np.cumsum(~ordered_truth)
    ends = np.flatnonzero(np.append(ordered_scores[1:] != ordered_scores[:-1], True))
    recall = true_positives[ends] / positives
    precision = true_positives[ends] / (true_positives[ends] + false_positives[ends])
    return float((np.diff(recall, prepend=0.0) * precision).sum())


def validation_summary(pos, neg, labels, detection_probability, fixed_index=BINS // 2,
                       au_fp_cap=None, exact_macro_ap=None):
    """Threshold-dependent pixel metrics from per-image histograms.

    pos, neg: [N, BINS] counts of valid ground-truth-positive / negative pixels per probability bin.
    labels: 1 for tampered (Tp) images, 0 for authentic (Au) images.
    au_fp_cap: the "constrained" threshold maximises macro F1 among thresholds whose authentic-image pixel
        false-positive rate is <= the cap (the unconstrained best ignores authentic images entirely).
    exact_macro_ap: exact mean per-image AP computed from continuous scores; the histogram AP is approximate.
    """
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    tampered = labels == 1
    authentic = ~tampered
    if not tampered.any() or not authentic.any():
        raise ValueError('Validation needs both tampered and authentic images')
    tp_all = reverse_cumsum(pos)
    fp_all = reverse_cumsum(neg)
    positives_per_image = pos.sum(axis=1)
    tp = tp_all[tampered]
    fp = fp_all[tampered]
    p = positives_per_image[tampered][:, None]
    f1 = 2 * tp / np.maximum(2 * tp + fp + (p - tp), 1e-12)          # [Ntp, BINS]
    macro_f1_curve = f1.mean(axis=0)                                  # [BINS]
    best = int(macro_f1_curve.argmax())
    micro_curve = 2 * tp.sum(0) / np.maximum(2 * tp.sum(0) + fp.sum(0) + (p.sum() - tp.sum(0)), 1e-12)
    authentic_valid = (pos[authentic] + neg[authentic]).sum()
    authentic_fp_rate = fp_all[authentic].sum(axis=0) / authentic_valid
    authentic_alarm = (fp_all[authentic] > 0).mean(axis=0)
    cumulative_tp = np.cumsum(pos[tampered][:, ::-1], axis=1)
    cumulative_fp = np.cumsum(neg[tampered][:, ::-1], axis=1)
    recall = cumulative_tp / p
    precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1.0)
    average_precision = (np.diff(recall, axis=1, prepend=0.0) * precision).sum(axis=1)
    bins = pos.shape[1]
    if au_fp_cap is None:
        constrained, met = best, True
    else:
        allowed = np.flatnonzero(authentic_fp_rate <= au_fp_cap)
        if allowed.size:
            sub = macro_f1_curve[allowed]
            constrained, met = int(allowed[len(sub) - 1 - int(np.argmax(sub[::-1]))]), True   # ties -> higher threshold
        else:
            constrained, met = bins - 1, False
    histogram_ap = float(average_precision.mean())
    return {
        'au_fp_cap': au_fp_cap,
        'constraint_met': bool(met),
        'threshold_constrained': constrained / bins,
        'macro_f1_constrained': float(macro_f1_curve[constrained]),
        'micro_f1_constrained': float(micro_curve[constrained]),
        'au_pixel_fp_rate_constrained': float(authentic_fp_rate[constrained]),
        'au_alarm_rate_constrained': float(authentic_alarm[constrained]),
        'threshold_fixed': fixed_index / pos.shape[1],
        'macro_f1_fixed': float(macro_f1_curve[fixed_index]),
        'micro_f1_fixed': float(micro_curve[fixed_index]),
        'au_pixel_fp_rate_fixed': float(authentic_fp_rate[fixed_index]),
        'au_alarm_rate_fixed': float(authentic_alarm[fixed_index]),
        'threshold_best': best / pos.shape[1],
        'macro_f1_best': float(macro_f1_curve[best]),
        'micro_f1_best': float(micro_curve[best]),
        'au_pixel_fp_rate_best': float(authentic_fp_rate[best]),
        'au_alarm_rate_best': float(authentic_alarm[best]),
        'macro_ap': float(exact_macro_ap) if exact_macro_ap is not None else histogram_ap,
        'macro_ap_histogram_approx': histogram_ap,
        'detection_auc': auc_score(detection_probability, labels),
    }


# ----------------------------------------------------------------------------- references and selection
METRIC_KEYS = {
    'macro_f1': ('tp_pixel_macro_f1', 'macro_f1_fixed', 'Tp_macro_F1', 'tp_macro_f1_dice', 'validation_macro_f1', 'macro_f1_constrained', 'macro_f1'),
    'detection_auc': ('detection_auc', 'validation_detection_auc'),
}
_SKIP_KEYS = ('history', 'sample_geometry')       # per-epoch lists must never be mistaken for the final result


def extract_reference_metrics(summary):
    """Find macro F1 and detection AUC inside an earlier run's summary.json whatever its exact layout.
    Keys are searched in priority order and the path where each value was found is reported, so a wrong
    pick is visible. Per-epoch history lists are never searched."""
    def record(metrics, path, **context):
        """All metrics in a record come from ONE declared checkpoint/policy."""
        aliases = {
            'macro_f1': ('Tp_macro_F1', 'tp_macro_f1_dice', 'tp_pixel_macro_f1', 'macro_f1_fixed'),
            'pixel_ap': ('macro_pixel_AP_Tp_exact_logits', 'tp_macro_pixel_ap', 'macro_ap'),
            'detection_auc': ('detection_auc',),
            'au_pixel_fp': ('Au_pixel_FP_rate', 'au_pixel_fp', 'au_pixel_false_positive_rate'),
        }
        values, locations = {}, {}
        for target, keys in aliases.items():
            key = next((k for k in keys if isinstance(metrics.get(k), (int, float))
                        and not isinstance(metrics[k], bool)), None)
            if key is not None:
                values[target] = float(metrics[key])
                locations[target] = path + '/' + key
        if 'macro_f1' not in values or 'detection_auc' not in values:
            raise ValueError('Incomplete known reference record: ' + path)
        return {**context, **values, 'found_at': locations}

    status = summary.get('status', '') if isinstance(summary, dict) else ''
    if status == 'RESNET18_LOW_LR_CONTINUATION_512_EXECUTION_PASSED':
        selected = summary['selected']
        return record(selected['metrics'], '/selected/metrics', arm='baseline',
                      epoch=selected['epoch'], comparison='best_F1_secondary', pixel_threshold=0.5)
    if status == 'RESNET18_MATCHED_LOW_LR_512_EXECUTION_PASSED':
        rows = summary['comparison']
        expected = {(comparison, arm) for comparison in ('fixed_epoch23_primary',
                    'fixed_epoch23_common_FP_cap_secondary', 'best_F1_secondary')
                    for arm in ('baseline', 'conv', 'transformer')}
        found = [(r['comparison'], r['arm']) for r in rows]
        if len(found) != len(set(found)) or set(found) != expected:
            raise ValueError('Missing/duplicate stage30 comparison rows')
        return {'rows': [record(r, '/comparison[%d]' % i, arm=r['arm'], epoch=r['epoch'],
                         comparison=r['comparison'], pixel_threshold=r['pixel_threshold'])
                         for i, r in enumerate(rows)],
                'note': 'Primary=fixed epoch23 at 0.5; best checkpoint and FP-cap policies are secondary.'}
    if status == 'UNET_512_FULL_TRAIN_EXECUTION_PASSED':
        selected = summary['selected_epoch']
        return record(selected['metrics'], '/selected_epoch/metrics', arm='unet31',
                      epoch=selected['epoch'], comparison='best_validation_loss', pixel_threshold=0.5)

    best = {}

    def walk(node, path):
        if isinstance(node, dict):
            for key, value in node.items():
                for metric, names in METRIC_KEYS.items():
                    if key in names and isinstance(value, (int, float)) and not isinstance(value, bool):
                        rank = names.index(key)
                        if metric not in best or rank < best[metric][0]:
                            best[metric] = (rank, float(value), path + '/' + key)
                if key not in _SKIP_KEYS:
                    walk(value, path + '/' + key)
        elif isinstance(node, list):
            for index, value in enumerate(node[:50]):
                walk(value, '%s[%d]' % (path, index))

    walk(summary, '')
    if not best:
        keys = list(summary.keys())[:25] if isinstance(summary, dict) else []
        return {'unreadable': 'no known metric key found', 'top_level_keys': keys}
    result = {metric: value for metric, (_, value, _) in best.items()}
    result['found_at'] = {metric: where for metric, (_, _, where) in best.items()}
    return result


def epoch_selection(summary, metric):
    """(eligible, score). Only epochs whose chosen threshold satisfies the authentic-image false-positive cap may
    become the best checkpoint, whatever metric ranks them, because the frozen policy needs that threshold."""
    if metric not in ('macro_f1_constrained', 'macro_f1_fixed', 'macro_ap'):
        raise ValueError('Unknown selection metric: ' + str(metric))
    return bool(summary['constraint_met']), float(summary[metric])


# ----------------------------------------------------------------------------- schedule
def lr_factor(step, warmup_steps, total_steps, floor, mode='cosine'):
    """Linear warmup to 1.0, then cosine decay to `floor` (mode 'cosine') or a constant 1.0 (mode 'constant')."""
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    if mode == 'constant':
        return 1.0
    if mode != 'cosine':
        raise ValueError('Unknown schedule mode: ' + str(mode))
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def set_learning_rates(optimizer, base_rates, factor):
    for group, base in zip(optimizer.param_groups, base_rates):
        group['lr'] = base * factor


# ----------------------------------------------------------------------------- data
def batch_iterator(dataset, indices, batch_size, collate, threads=0, prefetch=4):
    """Yield collated batches in the given order. With threads > 0, whole batches are decoded in a thread pool
    (OpenCV releases the GIL while decoding) and queued ahead; order is preserved and exceptions propagate."""
    indices = list(indices)
    chunks = [indices[i:i + batch_size] for i in range(0, len(indices), batch_size)]

    def load(chunk):
        return collate([dataset[i] for i in chunk])

    if threads <= 0:
        for chunk in chunks:
            yield load(chunk)
        return
    with ThreadPoolExecutor(max_workers=threads) as pool:
        pending = deque()
        source = iter(chunks)
        for _ in range(max(1, prefetch)):
            chunk = next(source, None)
            if chunk is None:
                break
            pending.append(pool.submit(load, chunk))
        while pending:
            batch = pending.popleft().result()
            chunk = next(source, None)
            if chunk is not None:
                pending.append(pool.submit(load, chunk))
            yield batch
