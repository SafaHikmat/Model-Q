"""Own lightweight RGB+SRM prototype; not an HDF-Net reproduction.

Same RGB encoder, decoder and heads as baseline32/initial13. Six independent
zero-initialized 1x1 additions allow an exact step-zero RGB reference. The new
stream uses 9 fixed signed residual maps and a small separable CNN pyramid.
SRM coefficient provenance and numerical choices are in srm_math38.py.
"""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BASE13 = next((p / '13_ResNet18_Baseline_512' for p in HERE.parents
               if (p / '13_ResNet18_Baseline_512' / 'resnet18_baseline_512.py').is_file()), None)
if BASE13 is None:
    raise FileNotFoundError('Extract folder38 beside 13_ResNet18_Baseline_512 in PRE-FINAL.')
sys.path.insert(0, str(BASE13))

import torch
from torch import nn
from torch.nn import functional as F
from resnet18_baseline_512 import ResNet18Baseline512
from srm_math38 import kernels_numpy, SRM_WIDTHS, RGB_WIDTHS, TRUNCATION


def rectangle_boxes(valid):
    if valid.ndim != 4 or valid.shape[1] != 1:
        raise ValueError('Expected valid mask [B,1,H,W]')
    if not torch.isfinite(valid).all() or not torch.all((valid == 0) | (valid == 1)):
        raise ValueError('Valid mask must be finite and binary')
    v = valid[:, 0].bool()
    rows, cols = v.any(2), v.any(1)
    if not rows.any(1).all():
        raise ValueError('Every image needs a nonempty valid rectangle')
    top = rows.int().argmax(1)
    bottom = v.shape[1] - rows.flip(1).int().argmax(1)
    left = cols.int().argmax(1)
    right = v.shape[2] - cols.flip(1).int().argmax(1)
    if not torch.equal(v.flatten(1).sum(1), (bottom - top) * (right - left)):
        raise ValueError('Valid mask is not one filled rectangle')
    return torch.stack((top, bottom, left, right), 1).detach().cpu().tolist()


class FixedSRM38(nn.Module):
    def __init__(self):
        super().__init__()
        # RGB-major order: R_KB,R_KV,R_H, G_KB,G_KV,G_H, B_KB,B_KV,B_H.
        self.register_buffer('kernel', torch.from_numpy(kernels_numpy()).unsqueeze(1).repeat(3, 1, 1, 1))

    def forward(self, image, valid):
        if image.ndim != 4 or image.shape[1] != 3 or image.shape[0] != valid.shape[0] or image.shape[2:] != valid.shape[2:]:
            raise ValueError('RGB/valid tensor shape mismatch')
        boxes = rectangle_boxes(valid)
        result = []
        # The fixed filters run in FP32 even under a surrounding AMP context.
        with torch.autocast(device_type=image.device.type, enabled=False):
            for i, (top, bottom, left, right) in enumerate(boxes):
                crop = image[i:i+1, :, top:bottom, left:right].float()
                if not torch.isfinite(crop).all() or crop.min() < 0 or crop.max() > 1:
                    raise ValueError('Valid RGB values must be finite in [0,1]')
                mode = 'reflect' if min(bottom-top, right-left) > 2 else 'replicate'
                extended = F.pad(crop * 255., (2, 2, 2, 2), mode=mode)
                residual = F.conv2d(extended, self.kernel.float(), groups=3)
                residual = residual.clamp(-TRUNCATION, TRUNCATION) / TRUNCATION
                result.append(F.pad(residual, (left, image.shape[3]-right, top, image.shape[2]-bottom)))
        return torch.cat(result, 0)


class SmallSRMLevel38(nn.Sequential):
    def __init__(self, incoming, width, stride):
        super().__init__(
            nn.Conv2d(incoming, incoming, 3, stride=stride, padding=1, groups=incoming, bias=False),
            nn.Conv2d(incoming, width, 1, bias=False), nn.GroupNorm(4, width), nn.ReLU(inplace=False),
            nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False),
            nn.Conv2d(width, width, 1, bias=False), nn.GroupNorm(4, width), nn.ReLU(inplace=False))


class ResNet18SRM38(ResNet18Baseline512):
    def __init__(self, branch_seed=2026):
        super().__init__(pretrained=False)
        self.srm_filter = FixedSRM38()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(branch_seed)
            levels, incoming = [], 9
            for i, width in enumerate(SRM_WIDTHS):
                levels.append(SmallSRMLevel38(incoming, width, 1 if i == 0 else 2))
                incoming = width
            self.srm_encoder = nn.ModuleList(levels)
            self.srm_fusion = nn.ModuleList(nn.Conv2d(a, b, 1, bias=False)
                                          for a, b in zip(SRM_WIDTHS, RGB_WIDTHS))
            for projection in self.srm_fusion:
                nn.init.zeros_(projection.weight)

    def residual_pyramid(self, image, valid):
        z = self.srm_filter(image, valid)
        pyramid = []
        for level in self.srm_encoder:
            z = level(z)
            support = F.adaptive_avg_pool2d(valid.float(), z.shape[-2:]) > 0
            z = z.masked_fill(~support, 0)
            pyramid.append(z)
        return pyramid

    def add_srm(self, features, residual, valid, index):
        support = F.adaptive_avg_pool2d(valid.float(), features.shape[-2:]) > 0
        delta = self.srm_fusion[index](residual).masked_fill(~support, 0)
        return features + delta

    def forward(self, image, valid_mask):
        if image.ndim != 4 or image.shape[1:] != (3, 512, 512):
            raise ValueError('Expected RGB [B,3,512,512]')
        if valid_mask.shape != (image.shape[0], 1, 512, 512):
            raise ValueError('Expected valid mask [B,1,512,512]')
        s = self.residual_pyramid(image, valid_mask)
        x = (image - self.image_mean) / self.image_std
        f0 = self.add_srm(self.full_resolution(x), s[0], valid_mask, 0)
        f1 = self.add_srm(self.encoder['stem'](x), s[1], valid_mask, 1)
        f2 = self.add_srm(self.encoder['layer1'](self.encoder['pool'](f1)), s[2], valid_mask, 2)
        f3 = self.add_srm(self.encoder['layer2'](f2), s[3], valid_mask, 3)
        f4 = self.add_srm(self.encoder['layer3'](f3), s[4], valid_mask, 4)
        f5 = self.add_srm(self.encoder['layer4'](f4), s[5], valid_mask, 5)
        y = self.up4(self.join(f5, f4))
        y = self.up3(self.join(y, f3))
        y = self.up2(self.join(y, f2))
        y = self.up1(self.join(y, f1))
        y = self.up0(self.join(y, f0))
        return {'mask_logits': self.mask_head(y),
                'detection_logits': self.detection_head(f5, valid_mask)}
