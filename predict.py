"""Run Model-Q (3 x ResNet34 + SRM, 4 flips) on one image or a folder of images.

Model-Q is the final model of the paper
"Removing Format and Compression Shortcuts for a More Reliable Evaluation of
Deep Learning-Based Image Tampering Detection and Localization".

Inference follows the paper exactly:
  * native resolution, 512 x 512 tiles with a stride of 384, overlapping tile logits averaged;
  * 4 flips (none, horizontal, vertical, both) for each of the 3 networks = 12 passes;
  * pixel logits averaged over the 12 passes, then sigmoid;
  * image score = sigmoid of the mean (over passes) of the highest tile detection logit;
  * frozen thresholds chosen on validation data only (see THRESHOLDS below).

Usage:
  python predict.py --weights WEIGHTS_FOLDER --input image.jpg
  python predict.py --weights WEIGHTS_FOLDER --input my_images/ --thresholds imd2020 --out results/

WEIGHTS_FOLDER must hold seed2026.pt, seed2027.pt and seed2028.pt (from the weights archive).
For each image the script writes <name>_mask.png (binary mask) and <name>_prob.png
(probability map, 0-255), and prints the image score and decision.
"""
from pathlib import Path
import argparse
import sys

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
import torchvision

SIZE, STRIDE = 512, 384
FLIPS = ('id', 'h', 'v', 'hv')
SEEDS = (2026, 2027, 2028)
# Frozen thresholds of Model-Q (validation only). Use 'casia' for CASIA-like images (also used for CASIA v1.0).
THRESHOLDS = {'casia': {'pixel': 0.393, 'image': 0.634},
              'imd2020': {'pixel': 0.698, 'image': 0.973}}
IMAGE_MEAN, IMAGE_STD = (.485, .456, .406), (.229, .224, .225)

# ---------------------------------------------------------------- SRM filters (3 filters x 3 colour channels)
RAW_KERNELS = (
    ((0, 0, 0, 0, 0), (0, -1, 2, -1, 0), (0, 2, -4, 2, 0), (0, -1, 2, -1, 0), (0, 0, 0, 0, 0)),
    ((-1, 2, -2, 2, -1), (2, -6, 8, -6, 2), (-2, 8, -12, 8, -2), (2, -6, 8, -6, 2), (-1, 2, -2, 2, -1)),
    ((0, 0, 0, 0, 0), (0, 0, 0, 0, 0), (0, 1, -2, 1, 0), (0, 0, 0, 0, 0), (0, 0, 0, 0, 0)))
DIVISORS = (4., 12., 2.)
SRM_WIDTHS = (8, 16, 24, 32, 48, 64)
RGB_WIDTHS = (16, 64, 64, 128, 256, 512)
TRUNCATION = 3.


def valid_boxes(valid):
    v = valid[:, 0].bool()
    rows, cols = v.any(2), v.any(1)
    top = rows.int().argmax(1); bottom = v.shape[1] - rows.flip(1).int().argmax(1)
    left = cols.int().argmax(1); right = v.shape[2] - cols.flip(1).int().argmax(1)
    return torch.stack((top, bottom, left, right), 1).cpu().tolist()


class FixedSRM(nn.Module):
    def __init__(self):
        super().__init__()
        k = np.asarray(RAW_KERNELS, np.float32) / np.asarray(DIVISORS, np.float32)[:, None, None]
        self.register_buffer('kernel', torch.from_numpy(k).unsqueeze(1).repeat(3, 1, 1, 1))

    def forward(self, image, valid):
        out = []
        for i, (t, b, l, r) in enumerate(valid_boxes(valid)):
            crop = image[i:i + 1, :, t:b, l:r].float()
            mode = 'reflect' if min(b - t, r - l) > 2 else 'replicate'
            res = F.conv2d(F.pad(crop * 255., (2, 2, 2, 2), mode=mode), self.kernel.float(), groups=3)
            res = res.clamp(-TRUNCATION, TRUNCATION) / TRUNCATION
            out.append(F.pad(res, (l, image.shape[3] - r, t, image.shape[2] - b)))
        return torch.cat(out, 0)


class SRMLevel(nn.Sequential):
    def __init__(self, incoming, width, stride):
        super().__init__(
            nn.Conv2d(incoming, incoming, 3, stride=stride, padding=1, groups=incoming, bias=False),
            nn.Conv2d(incoming, width, 1, bias=False), nn.GroupNorm(4, width), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False),
            nn.Conv2d(width, width, 1, bias=False), nn.GroupNorm(4, width), nn.ReLU())


class ConvBlock(nn.Sequential):
    def __init__(self, incoming, outgoing):
        super().__init__(nn.Conv2d(incoming, outgoing, 3, padding=1, bias=False), nn.GroupNorm(4, outgoing), nn.ReLU(),
                         nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False), nn.GroupNorm(4, outgoing), nn.ReLU())


class MaskedDetectionHead(nn.Module):
    """Valid-region average + max pooling, then one linear layer."""
    def __init__(self, channels):
        super().__init__()
        self.classifier = nn.Linear(2 * channels, 1)

    def forward(self, features, valid):
        w = F.adaptive_avg_pool2d(valid.to(features.dtype), features.shape[-2:])
        avg = (features * w).sum((2, 3)) / w.sum((2, 3))
        mx = features.masked_fill(~(w > 0), torch.finfo(features.dtype).min).amax((2, 3))
        return self.classifier(torch.cat((avg, mx), 1)).squeeze(1)


class ModelQNet(nn.Module):
    """ResNet34 encoder + RGB U-Net style decoder + SRM residual branch + mask and image heads."""
    def __init__(self):
        super().__init__()
        r = torchvision.models.resnet34(weights=None)
        self.encoder = nn.ModuleDict({'stem': nn.Sequential(r.conv1, r.bn1, r.relu), 'pool': r.maxpool,
                                      'layer1': r.layer1, 'layer2': r.layer2, 'layer3': r.layer3, 'layer4': r.layer4})
        self.full_resolution = ConvBlock(3, 16)
        self.up4, self.up3 = ConvBlock(512 + 256, 128), ConvBlock(128 + 128, 64)
        self.up2, self.up1, self.up0 = ConvBlock(64 + 64, 32), ConvBlock(32 + 64, 16), ConvBlock(16 + 16, 16)
        self.mask_head = nn.Conv2d(16, 1, 1)
        self.detection_head = MaskedDetectionHead(512)
        self.register_buffer('image_mean', torch.tensor(IMAGE_MEAN).view(1, 3, 1, 1))
        self.register_buffer('image_std', torch.tensor(IMAGE_STD).view(1, 3, 1, 1))
        self.srm_filter = FixedSRM()
        levels, incoming = [], 9
        for i, width in enumerate(SRM_WIDTHS):
            levels.append(SRMLevel(incoming, width, 1 if i == 0 else 2)); incoming = width
        self.srm_encoder = nn.ModuleList(levels)
        self.srm_fusion = nn.ModuleList(nn.Conv2d(a, b, 1, bias=False) for a, b in zip(SRM_WIDTHS, RGB_WIDTHS))

    @staticmethod
    def join(x, skip):
        return torch.cat((F.interpolate(x, size=skip.shape[-2:], mode='nearest'), skip), 1)

    def add_srm(self, features, residual, valid, i):
        support = F.adaptive_avg_pool2d(valid.float(), features.shape[-2:]) > 0
        return features + self.srm_fusion[i](residual).masked_fill(~support, 0)

    def forward(self, image, valid):
        z, s = self.srm_filter(image, valid), []
        for level in self.srm_encoder:
            z = level(z)
            z = z.masked_fill(~(F.adaptive_avg_pool2d(valid.float(), z.shape[-2:]) > 0), 0); s.append(z)
        x = (image - self.image_mean) / self.image_std
        f0 = self.add_srm(self.full_resolution(x), s[0], valid, 0)
        f1 = self.add_srm(self.encoder['stem'](x), s[1], valid, 1)
        f2 = self.add_srm(self.encoder['layer1'](self.encoder['pool'](f1)), s[2], valid, 2)
        f3 = self.add_srm(self.encoder['layer2'](f2), s[3], valid, 3)
        f4 = self.add_srm(self.encoder['layer3'](f3), s[4], valid, 4)
        f5 = self.add_srm(self.encoder['layer4'](f4), s[5], valid, 5)
        y = self.up4(self.join(f5, f4)); y = self.up3(self.join(y, f3)); y = self.up2(self.join(y, f2))
        y = self.up1(self.join(y, f1)); y = self.up0(self.join(y, f0))
        return self.mask_head(y)[:, 0], self.detection_head(f5, valid)


# ---------------------------------------------------------------- tiling at native resolution
def starts(length):
    if length <= SIZE:
        return [0]
    out = list(range(0, length - SIZE + 1, STRIDE))
    if out[-1] != length - SIZE:
        out.append(length - SIZE)
    return out


def tiles(w, h):
    return [(x, y, min(w, SIZE), min(h, SIZE)) for y in starts(h) for x in starts(w)]


def make_patch(rgb, box):
    x, y, w, h = box
    top, left = (SIZE - h) // 2, (SIZE - w) // 2
    patch = np.zeros((SIZE, SIZE, 3), np.uint8); valid = np.zeros((SIZE, SIZE), np.uint8)
    patch[top:top + h, left:left + w] = rgb[y:y + h, x:x + w]; valid[top:top + h, left:left + w] = 1
    return patch, valid


def flip(a, kind):
    if kind == 'h': return np.ascontiguousarray(a[:, ::-1])
    if kind == 'v': return np.ascontiguousarray(a[::-1, :])
    if kind == 'hv': return np.ascontiguousarray(a[::-1, ::-1])
    return a


@torch.no_grad()
def one_pass(model, rgb, device, batch=4):
    h, w = rgb.shape[:2]; grid = tiles(w, h)
    total = np.zeros((h, w), np.float32); count = np.zeros((h, w), np.float32); det = []
    for i in range(0, len(grid), batch):
        part = [make_patch(rgb, b) for b in grid[i:i + batch]]
        x = torch.from_numpy(np.stack([p.transpose(2, 0, 1) for p, _ in part]).astype(np.float32) / 255).to(device)
        v = torch.from_numpy(np.stack([q[None] for _, q in part]).astype(np.float32)).to(device)
        logits, scores = model(x, v)
        for (bx, by, bw, bh), lg in zip(grid[i:i + batch], logits.float().cpu().numpy()):
            top, left = (SIZE - bh) // 2, (SIZE - bw) // 2
            total[by:by + bh, bx:bx + bw] += lg[top:top + bh, left:left + bw]; count[by:by + bh, bx:bx + bw] += 1
        det.extend(scores.float().cpu().tolist())
    return total / count, max(det)


def predict(models, rgb, device):
    total, det = np.zeros(rgb.shape[:2], np.float64), 0.0
    for model in models:
        for kind in FLIPS:
            lg, d = one_pass(model, flip(rgb, kind), device)
            total += flip(lg, kind); det += d
    n = len(models) * len(FLIPS)
    sigmoid = lambda z: 1 / (1 + np.exp(-z))
    return sigmoid(total / n).astype(np.float32), float(sigmoid(det / n))


def load_models(folder, device):
    models = []
    for seed in SEEDS:
        path = Path(folder) / f'seed{seed}.pt'
        if not path.is_file():
            sys.exit(f'Missing weights file: {path}')
        saved = torch.load(path, map_location='cpu', weights_only=True)
        state = saved['model_state_dict'] if 'model_state_dict' in saved else saved
        model = ModelQNet(); model.load_state_dict(state, strict=True)
        models.append(model.to(device).eval())
    return models


def main():
    ap = argparse.ArgumentParser(description='Model-Q tampering localization (3 x ResNet34 + SRM, 4 flips).')
    ap.add_argument('--weights', required=True, help='folder with seed2026.pt, seed2027.pt, seed2028.pt')
    ap.add_argument('--input', required=True, help='an image file or a folder of images')
    ap.add_argument('--out', default='predictions', help='output folder (default: predictions)')
    ap.add_argument('--thresholds', choices=tuple(THRESHOLDS), default='casia')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    device = torch.device(a.device); thr = THRESHOLDS[a.thresholds]
    models = load_models(a.weights, device)
    src = Path(a.input)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp')) \
        if src.is_dir() else [src]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    print(f'{len(files)} image(s) | thresholds {a.thresholds}: pixel {thr["pixel"]}, image {thr["image"]} | {device}')
    for f in files:
        with Image.open(f) as im:
            rgb = np.ascontiguousarray(np.asarray(im.convert('RGB')), dtype=np.uint8)
        prob, score = predict(models, rgb, device)
        Image.fromarray(((prob >= thr['pixel']) * 255).astype(np.uint8)).save(out / f'{f.stem}_mask.png')
        Image.fromarray(np.round(prob * 255).astype(np.uint8)).save(out / f'{f.stem}_prob.png')
        print(f'{f.name}: image score {score:.3f} -> {"tampered" if score >= thr["image"] else "authentic"} | '
              f'tampered pixels {(prob >= thr["pixel"]).mean() * 100:.2f}%')


if __name__ == '__main__':
    main()
