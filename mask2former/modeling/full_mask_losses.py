"""Full-image mask losses, including the existing exact bilinear CUDA backend."""
from pathlib import Path
import sys

import torch
import torch.nn.functional as F


def dense_pairwise_costs(logits, masks):
    full = F.interpolate(logits[:, None].float(), size=masks.shape[-2:],
                         mode='bilinear', align_corners=False)[:, 0].flatten(1)
    target = masks.flatten(1).float()
    with torch.autocast(device_type=logits.device.type, enabled=False):
        bce = (F.softplus(full).sum(-1)[:, None] - full @ target.T) / full.shape[-1]
        probability = full.sigmoid()
        numerator = 2 * (probability @ target.T)
        denominator = probability.sum(-1)[:, None] + target.sum(-1)[None]
        dice = 1 - (numerator + 1) / (denominator + 1)
    return bce, dice


def dense_matched_losses(logits, masks, num_masks):
    full = F.interpolate(logits[:, None].float(), size=masks.shape[-2:],
                         mode='bilinear', align_corners=False)[:, 0].flatten(1)
    target = masks.flatten(1).float()
    with torch.autocast(device_type=logits.device.type, enabled=False):
        bce = F.binary_cross_entropy_with_logits(full, target, reduction='none').mean(-1)
        probability = full.sigmoid()
        dice = 1 - (2 * (probability * target).sum(-1) + 1) / (probability.sum(-1) + target.sum(-1) + 1)
    return {'loss_mask': bce.sum() / num_masks, 'loss_dice': dice.sum() / num_masks}


def cuda_backend():
    # Load the pinned in-tree implementation explicitly. Missing/incompatible
    # extensions are errors; never silently switch objectives or sample points.
    source = str(Path(__file__).resolve().parents[2] / 'mask-losses' / 'src')
    if source not in sys.path:
        sys.path.insert(0, source)
    import mask_losses
    return mask_losses


@torch.no_grad()
def prepare_full_targets(outputs, targets):
    logits = outputs['pred_masks']
    if logits.device.type != 'cuda':
        raise ValueError('full_cuda requires CUDA; use full for the explicit PyTorch reference')
    if any('mask_valid' in target for target in targets):
        raise ValueError('full_cuda does not support per-target ignored pixels')
    sizes = {tuple(target['masks'].shape[-2:]) for target in targets}
    if len(sizes) != 1:
        raise ValueError('full_cuda requires a common padded target size')
    counts = [len(t['labels']) for t in targets]
    height, width = next(iter(sizes))
    padded = torch.zeros((len(targets), max(1, max(counts, default=0)), height, width),
                         device=logits.device, dtype=torch.uint8)
    for image, target in enumerate(targets):
        padded[image, :counts[image]] = target['masks'].to(device=logits.device, dtype=torch.uint8)
    return cuda_backend().cuda_hungarian_full_target_data(
        padded, counts, batch_size=len(targets), feature_height=logits.shape[-2],
        feature_width=logits.shape[-1], dtype=torch.float32, device=logits.device)


@torch.no_grad()
def classification_matching_cost(matcher, outputs, targets):
    logits = outputs['pred_logits'].float()
    probability = (logits.softmax(-1)[..., :-1] if getattr(matcher, 'standard_classification', False)
                   else logits[..., :-1].softmax(-1))
    extra = logits.new_zeros((len(targets), logits.shape[1], max(1, max(len(t['labels']) for t in targets))))
    for image, target in enumerate(targets):
        count = len(target['labels'])
        objects = target.get('num_object_targets', count)
        extra[image, :, :count] = -matcher.cost_class * probability[image][:, target['labels']]
        extra[image, :, objects:count] = 0
        if 'gt_query_bias_logits' in outputs:
            extra[image, :, :objects] -= matcher.cost_query_bias * outputs['gt_query_bias_logits'][image].float().sigmoid().T
        elif 'query_bias_logits' in outputs:
            extra[image, :, :objects] -= matcher.cost_query_bias * outputs['query_bias_logits'][image].float().sigmoid()[:, None]
    return extra


def full_cuda_matching_loss(matcher, outputs, targets, target_data=None):
    if target_data is None:
        target_data = prepare_full_targets(outputs, targets)
    extra = classification_matching_cost(matcher, outputs, targets)
    with torch.autocast(device_type='cuda', enabled=False):
        result = cuda_backend().cuda_hungarian_full_loss_from_logits_and_target_data(
            outputs['pred_masks'].float().contiguous(), target_data,
            bce_weight=matcher.cost_mask, dice_weight=matcher.cost_dice,
            dice_alpha=1., pairwise_matching_cost=extra, distributed_normalization=False)
    counts = result.match_counts.tolist()
    indices = [(result.query_indices[b, :n], result.gt_indices[b, :n]) for b, n in enumerate(counts)]
    return indices, result
