"""Numeric specification for a compact SRM-inspired residual front end.

Three filters are a small commonly used subset, not the full Spatial Rich Model.
Coefficient reference: SCLBD/DeepfakeBench, training/detectors/srm_detector.py,
SRMConv2d_simple._build_kernel (KB/4, KV/12, horizontal second difference/2).
Own adaptations: independent RGB channels (9 residual maps), raw [0,255] units,
clip [-3,3]/3, valid-rectangle reflection padding. No per-image min/max scaling.
"""
import numpy as np

FILTER_NAMES = ('KB', 'KV', 'horizontal_second_difference')
DIVISORS = (4., 12., 2.)
RAW_KERNELS = (
    ((0, 0, 0, 0, 0), (0, -1, 2, -1, 0), (0, 2, -4, 2, 0),
     (0, -1, 2, -1, 0), (0, 0, 0, 0, 0)),
    ((-1, 2, -2, 2, -1), (2, -6, 8, -6, 2), (-2, 8, -12, 8, -2),
     (2, -6, 8, -6, 2), (-1, 2, -2, 2, -1)),
    ((0, 0, 0, 0, 0), (0, 0, 0, 0, 0), (0, 1, -2, 1, 0),
     (0, 0, 0, 0, 0), (0, 0, 0, 0, 0)),
)
SRM_WIDTHS = (8, 16, 24, 32, 48, 64)
RGB_WIDTHS = (16, 64, 64, 128, 256, 512)
TRUNCATION = 3.


def kernels_numpy():
    return np.asarray(RAW_KERNELS, dtype=np.float32) / np.asarray(DIVISORS, dtype=np.float32)[:, None, None]


def valid_box_numpy(valid):
    valid = np.asarray(valid)
    if valid.ndim != 2 or not np.isin(valid, (0, 1)).all() or not valid.any():
        raise ValueError('Expected a nonempty binary valid rectangle')
    ys, xs = np.where(valid)
    top, bottom, left, right = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    if int(valid.sum()) != (bottom - top) * (right - left):
        raise ValueError('Valid mask must be one filled rectangle')
    return top, bottom, left, right


def residual_numpy(image, valid):
    """Small-image CPU oracle; the model uses torch conv2d, not this loop."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3 or image.shape[0] != 3 or image.shape[1:] != np.shape(valid):
        raise ValueError('RGB/valid shapes differ')
    top, bottom, left, right = valid_box_numpy(valid)
    crop = image[:, top:bottom, left:right] * 255.
    if not np.isfinite(crop).all() or crop.min() < 0 or crop.max() > 255:
        raise ValueError('Valid RGB values must be finite in [0,1]')
    mode = 'reflect' if min(crop.shape[1:]) > 2 else 'edge'
    padded = np.pad(crop, ((0, 0), (2, 2), (2, 2)), mode=mode)
    result = np.zeros((9, *image.shape[1:]), dtype=np.float32)
    kernels = kernels_numpy()
    for channel in range(3):
        for k, kernel in enumerate(kernels):
            filtered = np.zeros(crop.shape[1:], dtype=np.float32)
            for y in range(5):
                for x in range(5):
                    filtered += kernel[y, x] * padded[channel, y:y + crop.shape[1], x:x + crop.shape[2]]
            result[channel * 3 + k, top:bottom, left:right] = np.clip(filtered, -TRUNCATION, TRUNCATION) / TRUNCATION
    return result


def branch_parameter_budget():
    # Each lightweight level: depthwise 3x3, 1x1, GN, ReLU, repeated once.
    encoder = 0
    incoming = 9
    for width in SRM_WIDTHS:
        encoder += 9 * incoming + incoming * width + 2 * width
        encoder += 9 * width + width * width + 2 * width
        incoming = width
    fusion = sum(a * b for a, b in zip(SRM_WIDTHS, RGB_WIDTHS))
    return {'srm_encoder': encoder, 'zero_init_fusion': fusion, 'total_added': encoder + fusion}
