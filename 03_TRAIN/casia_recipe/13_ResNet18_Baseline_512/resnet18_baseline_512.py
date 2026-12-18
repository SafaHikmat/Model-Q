"""ResNet18/ImageNet encoder + decoder + valid-region image detection head.

This is an exploratory baseline, not a claimed novel tampering architecture.
Input RGB is [0,1], 512x512. Only normalization is applied: no 224 crop/resize.
Encoder BatchNorm statistics stay frozen; affine parameters remain trainable.
"""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18,ResNet18_Weights
from masked_pooling_baseline_512 import MaskedDetectionHead

WEIGHTS_NAME='ResNet18_Weights.IMAGENET1K_V1'
IMAGE_MEAN=(.485,.456,.406)
IMAGE_STD=(.229,.224,.225)


class ConvBlock(nn.Sequential):
    def __init__(self,incoming,outgoing):
        super().__init__(nn.Conv2d(incoming,outgoing,3,padding=1,bias=False),
            nn.GroupNorm(4,outgoing),nn.ReLU(inplace=False),
            nn.Conv2d(outgoing,outgoing,3,padding=1,bias=False),
            nn.GroupNorm(4,outgoing),nn.ReLU(inplace=False))


class ResNet18Baseline512(nn.Module):
    def __init__(self,pretrained=True,weights_dir=None):
        super().__init__()
        if weights_dir is not None:
            torch.hub.set_dir(str(Path(weights_dir)))
        backbone=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        # The original ImageNet classifier is deliberately not included.
        self.encoder=nn.ModuleDict({'stem':nn.Sequential(backbone.conv1,backbone.bn1,backbone.relu),
            'pool':backbone.maxpool,'layer1':backbone.layer1,'layer2':backbone.layer2,
            'layer3':backbone.layer3,'layer4':backbone.layer4})
        self.full_resolution=ConvBlock(3,16)
        self.up4=ConvBlock(512+256,128)
        self.up3=ConvBlock(128+128,64)
        self.up2=ConvBlock(64+64,32)
        self.up1=ConvBlock(32+64,16)
        self.up0=ConvBlock(16+16,16)
        self.mask_head=nn.Conv2d(16,1,1)
        self.detection_head=MaskedDetectionHead(512)
        self.register_buffer('image_mean',torch.tensor(IMAGE_MEAN).view(1,3,1,1))
        self.register_buffer('image_std',torch.tensor(IMAGE_STD).view(1,3,1,1))
        self.train(True)

    def train(self,mode=True):
        super().train(mode)
        if hasattr(self,'encoder'):
            for module in self.encoder.modules():
                if isinstance(module,nn.BatchNorm2d):module.eval()
        return self

    @staticmethod
    def join(x,skip):
        # nearest keeps the deterministic CUDA policy used in previous checks.
        return torch.cat((F.interpolate(x,size=skip.shape[-2:],mode='nearest'),skip),dim=1)

    def forward(self,image,valid_mask):
        if image.ndim!=4 or image.shape[1:]!=(3,512,512):raise ValueError('Expected RGB [B,3,512,512]')
        if valid_mask.shape!=(image.shape[0],1,512,512):raise ValueError('Valid mask shape mismatch')
        x=(image-self.image_mean)/self.image_std
        # Raw black padding becomes the standard normalized black value.
        # valid_mask excludes it from losses/metrics/pooling, not convolutions.
        f0=self.full_resolution(x)
        f1=self.encoder['stem'](x)
        f2=self.encoder['layer1'](self.encoder['pool'](f1))
        f3=self.encoder['layer2'](f2)
        f4=self.encoder['layer3'](f3)
        f5=self.encoder['layer4'](f4)
        y=self.up4(self.join(f5,f4))
        y=self.up3(self.join(y,f3))
        y=self.up2(self.join(y,f2))
        y=self.up1(self.join(y,f1))
        y=self.up0(self.join(y,f0))
        return {'mask_logits':self.mask_head(y),
                'detection_logits':self.detection_head(f5,valid_mask)}

    def optimizer_groups(self):
        encoder=list(self.encoder.parameters())
        ids={id(p) for p in encoder}
        other=[p for p in self.parameters() if id(p) not in ids]
        return [{'params':encoder,'lr':1e-4,'name':'encoder'},
                {'params':other,'lr':1e-3,'name':'decoder_and_heads'}]
