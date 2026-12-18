"""Valid-region global pooling for future baseline and proposed detection heads."""
import torch
from torch import nn
from torch.nn import functional as F


class MaskedAvgMaxPool2d(nn.Module):
    """Concatenate valid-weighted mean and valid-cell maximum as [B, 2C].

    The input valid mask is defined at image resolution. Adaptive average pooling
    converts it to the fraction of valid image pixels represented by every feature
    cell. The mean uses that fraction as a weight. The maximum accepts any cell
    with nonzero valid support; this avoids inventing a large negative value when
    the valid rectangle is not aligned with the encoder stride.

    This removes direct zero-padding dilution from global pooling. It cannot remove
    padding effects already mixed into convolutional features or resize artifacts.
    """
    def forward(self, features, valid_mask):
        if features.ndim != 4 or valid_mask.ndim != 4:
            raise ValueError('features and valid_mask must have shape [B,C,H,W]')
        if valid_mask.shape[:2] != (features.shape[0], 1):
            raise ValueError('valid_mask must have shape [B,1,image_h,image_w]')
        if not torch.isfinite(features).all() or not torch.isfinite(valid_mask).all():
            raise ValueError('Nonfinite pooling input')
        if torch.any((valid_mask < 0) | (valid_mask > 1)):
            raise ValueError('valid_mask values must lie in [0,1]')

        weights = F.adaptive_avg_pool2d(
            valid_mask.to(dtype=features.dtype), features.shape[-2:])
        denominator = weights.sum(dim=(2, 3))
        if torch.any(denominator <= 0):
            raise ValueError('Every sample needs at least one valid feature cell')
        average = (features * weights).sum(dim=(2, 3)) / denominator

        supported = weights > 0
        floor = torch.finfo(features.dtype).min
        maximum = features.masked_fill(~supported, floor).amax(dim=(2, 3))
        if not torch.isfinite(maximum).all():
            raise ValueError('Masked maximum has no supported feature cell')
        return torch.cat((average, maximum), dim=1)


class MaskedDetectionHead(nn.Module):
    """Fixed avg+max pooling policy for both comparison model families."""
    def __init__(self, channels):
        super().__init__()
        if channels < 1:
            raise ValueError('channels must be positive')
        self.pool = MaskedAvgMaxPool2d()
        self.classifier = nn.Linear(2 * channels, 1)

    def forward(self, features, valid_mask):
        return self.classifier(self.pool(features, valid_mask)).squeeze(1)
