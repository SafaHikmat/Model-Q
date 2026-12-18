"""Unchanged numerical functions extracted from stage39; diagnostic use only."""
import torch
from torch.nn import functional as F
LR_ENCODER=1e-4
LR_REST=1e-3
WEIGHT_DECAY=1e-4
POS_WEIGHT=2.0
TVERSKY_ALPHA=0.3
TVERSKY_BETA=0.7
W_BCE,W_TVERSKY,W_DETECTION=1.0,1.0,0.5

def build_optimizer(model):
    encoder = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith('encoder.')]
    rest = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith('encoder.')]
    if not encoder or not rest:
        raise RuntimeError('Could not split encoder / non-encoder parameters by name')
    optimizer = torch.optim.AdamW([{'params': encoder, 'lr': LR_ENCODER}, {'params': rest, 'lr': LR_REST}],
                                  weight_decay=WEIGHT_DECAY)
    return optimizer, [LR_ENCODER, LR_REST], encoder + rest


def augment_batch(image, mask, valid, generator):
    n = image.shape[0]
    rotations = torch.randint(0, 4, (n,), generator=generator).tolist()
    flips = torch.randint(0, 2, (n,), generator=generator).tolist()
    images, masks, valids = [], [], []
    for i in range(n):
        transformed = []
        for tensor in (image[i], mask[i], valid[i]):
            tensor = torch.rot90(tensor, rotations[i], dims=(-2, -1))
            if flips[i]:
                tensor = torch.flip(tensor, dims=(-1,))
            transformed.append(tensor)
        images.append(transformed[0]); masks.append(transformed[1]); valids.append(transformed[2])
    return torch.stack(images), torch.stack(masks), torch.stack(valids)


def compute_loss(outputs, mask, label, valid):
    logits = outputs['mask_logits'].float()
    detection = outputs['detection_logits'].float()
    bce_map = F.binary_cross_entropy_with_logits(logits, mask, pos_weight=logits.new_tensor(POS_WEIGHT),
                                                 reduction='none')
    denominator = valid.flatten(1).sum(1).clamp_min(1.0)
    mask_bce = ((bce_map * valid).flatten(1).sum(1) / denominator).mean()
    detection_bce = F.binary_cross_entropy_with_logits(detection, label)
    tampered = label > 0.5
    if bool(tampered.any()):
        probability = (logits[tampered].sigmoid() * valid[tampered]).flatten(1)
        target = (mask[tampered] * valid[tampered]).flatten(1)
        true_positive = (probability * target).sum(1)
        false_positive = (probability * (1.0 - target)).sum(1)
        false_negative = ((1.0 - probability) * target).sum(1)
        tversky = 1.0 - (true_positive + 1e-6) / (
            true_positive + TVERSKY_ALPHA * false_positive + TVERSKY_BETA * false_negative + 1e-6)
        tversky_loss = tversky.mean()
    else:
        tversky_loss = logits.sum() * 0.0
    total = W_BCE * mask_bce + W_TVERSKY * tversky_loss + W_DETECTION * detection_bce
    return total, {'mask_bce': mask_bce, 'tversky': tversky_loss, 'detection_bce': detection_bce}
