"""Repeated whole-object matching slots and one-proposal-per-object teachers."""
import torch
from detectron2.utils.comm import get_world_size
from ..utils.misc import is_dist_avail_and_initialized


def repeat_object_targets(targets, copies):
    """Only whole objects enter matching; parts/fused annotations are excluded."""
    return [dict(labels=t['labels'].repeat_interleave(copies),
                 masks=t['masks'].repeat_interleave(copies, dim=0)) for t in targets]


@torch.no_grad()
def filter_extra_proposals(outputs, targets, indices, copies, min_iou,
                           require_correct_class=False, extra_iou_thresholds=(),
                           ignore_background_class=False):
    """Filter fixed-k matches, retaining the highest-IoU match for every represented GT.

    Rejected queries become unmatched/no-object. Indices still refer to repeated
    target slots; teachers map them back to original GTs after filtering.
    """
    import torch.nn.functional as F
    filtered = []
    for batch_index, (logits, target, (src, dst)) in enumerate(zip(outputs['pred_masks'], targets, indices)):
        if not len(src):
            filtered.append((src, dst))
            continue
        parents = (dst // copies).to(logits.device)
        # Only assigned pairs are needed. Bound the full-resolution temporary
        # storage, especially for high-k pools and large padded images.
        truth = target['masks'].to(logits.device)
        chunk = max(1, 4_194_304 // (truth.shape[-2] * truth.shape[-1]))
        quality_parts = []
        for start in range(0, len(src), chunk):
            stop = start + chunk
            predicted = F.interpolate(
                logits[src[start:stop].to(logits.device)].float()[:, None],
                size=truth.shape[-2:], mode='bilinear', align_corners=False)[:, 0] > 0
            masks = truth[parents[start:stop]].bool()
            intersection = (predicted & masks).sum((-2, -1))
            union = predicted.sum((-2, -1)) + masks.sum((-2, -1)) - intersection
            quality_parts.append(intersection.float() / union.clamp_min(1))
        quality = torch.cat(quality_parts)
        # Stable lexicographic ordering: parent, descending IoU, input position.
        # This avoids per-object nonzero/sort launches and GPU synchronizations.
        order = quality.argsort(descending=True, stable=True)
        order = order[parents[order].argsort(stable=True)]
        ordered_parents = parents[order]
        positions = torch.arange(len(src), device=logits.device)
        first = torch.cat((torch.ones(1, dtype=torch.bool, device=logits.device),
                           ordered_parents[1:] != ordered_parents[:-1]))
        starts = torch.where(first, positions, 0).cummax(0).values
        rank = torch.empty_like(positions)
        rank[order] = positions - starts
        if extra_iou_thresholds:
            thresholds = quality.new_tensor((min_iou, *extra_iou_thresholds))
            keep = quality > thresholds[rank]
        else:
            keep = quality > min_iou
        if require_correct_class:
            logits_cls = outputs['pred_logits'][batch_index]
            if ignore_background_class:
                logits_cls = logits_cls[..., :-1]
            classes = logits_cls.argmax(-1)
            keep &= classes[src.to(logits.device)] == target['labels'].to(logits.device)[parents]
        keep |= rank == 0
        filtered.append((src[keep.to(src.device)], dst[keep.to(dst.device)]))
    return filtered


def generate_proposal_permutations(indices, k, device):
    """Sample-major candidates: one uniformly sampled query per represented GT."""
    if k < 1:
        raise ValueError('At least one teacher candidate is required')
    groups = [[src[dst == parent].to(device) for parent in dst.unique(sorted=True)]
              for src, dst in indices]
    candidates = []
    for _ in range(k):
        for image_groups in groups:
            chosen = [queries[torch.randint(len(queries), (), device=device)]
                      for queries in image_groups]
            if chosen:
                chosen = torch.stack(chosen)
                candidates.append(chosen[torch.randperm(len(chosen), device=device)].tolist())
            else:
                candidates.append([])
    return candidates


def multiple_proposal_loss(criterion, outputs, targets):
    if getattr(criterion, 'mask_loss_type', 'point') != 'full_cuda':
        return _configured_multiple_proposal_loss(criterion, outputs, targets)
    from .full_mask_losses import prepare_full_targets, full_cuda_matching_loss
    from .assigned_full_mask_losses import assigned_full_losses, repeated_full_matching
    from detectron2.utils.events import get_event_storage
    min_iou = getattr(criterion, 'extra_proposal_min_iou', -1.)
    filtering = min_iou >= 0
    # Filtered mask losses use original GTs; only classification needs slots.
    repeated = ([dict(labels=t['labels'].repeat_interleave(criterion.proposals_per_gt))
                 for t in targets] if filtering else
                repeat_object_targets(targets, criterion.proposals_per_gt))
    metadata = prepare_full_targets(outputs, targets if filtering else repeated)
    def match(layer):
        if filtering:
            indices, costs = repeated_full_matching(
                criterion.matcher, layer, targets, metadata, criterion.proposals_per_gt)
            before = sum(len(q) for q, _ in indices)
            indices = filter_extra_proposals(layer, targets, indices, criterion.proposals_per_gt,
                min_iou, getattr(criterion, 'extra_proposal_require_correct_class', False),
                getattr(criterion, 'extra_proposal_iou_thresholds', ()),
                ignore_background_class=getattr(criterion, 'no_background_class', False))
            return indices, costs, before
        indices, result = full_cuda_matching_loss(criterion.matcher, layer, repeated, metadata)
        return indices, result, sum(len(q) for q, _ in indices)
    indices, main_result, before_filter = match(outputs)
    losses = {}
    for depth, layer in enumerate([outputs] + outputs.get('aux_outputs', [])):
        layer_indices, result, _ = (indices, main_result, before_filter) if depth == 0 else match(layer)
        count = outputs['pred_masks'].new_tensor([sum(len(q) for q, _ in layer_indices)])
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(count)
        count = (count / get_world_size()).clamp_min(1).item()
        if filtering:
            object_pairs = [(q, g // criterion.proposals_per_gt) for q, g in layer_indices]
            bce, dice = assigned_full_losses(layer, metadata, object_pairs, result)
        else:
            bce, dice = result.matched_bce_loss, result.matched_dice_loss
        values = criterion.loss_labels(layer, repeated, layer_indices, count)
        values.update(loss_mask=bce / count, loss_dice=dice / count)
        losses.update({key + ('' if depth == 0 else f'_{depth - 1}'): value
                       for key, value in values.items()})
    object_indices = [(src, dst // criterion.proposals_per_gt) for src, dst in indices]
    if criterion.object_decoder is not None:
        if criterion.object_rl_weight <= 0:
            losses.update(criterion.loss_object_decoder(outputs, object_indices, targets))
        if criterion.object_rl_weight > 0:
            losses.update(criterion.loss_object_rl(outputs, targets))
    storage = get_event_storage()
    represented = sum(dst.unique().numel() for _, dst in object_indices)
    objects = sum(len(t['labels']) for t in targets)
    storage.put_scalar('multiple_proposals/matched_queries', sum(len(src) for src, _ in indices) / len(targets))
    storage.put_scalar('multiple_proposals/objects_without_match', (objects - represented) / len(targets))
    storage.put_scalar('multiple_proposals/queries_per_represented_object',
                       sum(len(src) for src, _ in indices) / max(1, represented))
    if filtering:
        storage.put_scalar('multiple_proposals/filtered_queries',
                           (before_filter - sum(len(src) for src, _ in indices)) / len(targets))
    return losses


def _configured_multiple_proposal_loss(criterion, outputs, targets):
    """Use the existing point/block loss path for repeated whole-object targets."""
    from detectron2.utils.events import get_event_storage
    dynamic = getattr(criterion, 'dynamic_assignment', False)
    min_iou = getattr(criterion, 'extra_proposal_min_iou', -1.0)
    correct_class = getattr(criterion, 'extra_proposal_require_correct_class', False)
    thresholds = getattr(criterion, 'extra_proposal_iou_thresholds', ())
    ignore_bg = getattr(criterion, 'no_background_class', False)
    repeated = targets if dynamic else repeat_object_targets(targets, criterion.proposals_per_gt)
    indices = criterion.matcher(outputs, repeated)
    before_filter = sum(len(src) for src, _ in indices)
    if min_iou >= 0:
        indices = filter_extra_proposals(outputs, targets, indices, criterion.proposals_per_gt,
                                         min_iou, correct_class, thresholds,
                                         ignore_background_class=ignore_bg)
    count = outputs['pred_masks'].new_tensor([sum(len(src) for src, _ in indices)])
    if is_dist_avail_and_initialized():
        torch.distributed.all_reduce(count)
    count = (count / get_world_size()).clamp_min(1).item()
    losses = {}
    for depth, layer in enumerate([outputs] + outputs.get('aux_outputs', [])):
        layer_indices = indices if depth == 0 else criterion.matcher(layer, repeated)
        if min_iou >= 0 and depth > 0:
            layer_indices = filter_extra_proposals(layer, targets, layer_indices,
                                                    criterion.proposals_per_gt, min_iou, correct_class, thresholds,
                                                    ignore_background_class=ignore_bg)
        layer_count = count
        if (dynamic or min_iou >= 0) and depth > 0:
            matched = outputs['pred_masks'].new_tensor([sum(len(src) for src, _ in layer_indices)])
            if is_dist_avail_and_initialized():
                torch.distributed.all_reduce(matched)
            layer_count = (matched / get_world_size()).clamp_min(1).item()
        for loss in criterion.losses:
            values = criterion.get_loss(loss, layer, repeated, layer_indices, layer_count)
            losses.update({key + ('' if depth == 0 else f'_{depth - 1}'): value
                           for key, value in values.items()})
    object_indices = indices if dynamic else [(src, dst // criterion.proposals_per_gt) for src, dst in indices]
    if criterion.object_decoder is not None:
        if criterion.object_rl_weight <= 0:
            losses.update(criterion.loss_object_decoder(outputs, object_indices, targets))
        if criterion.object_rl_weight > 0:
            losses.update(criterion.loss_object_rl(outputs, targets))
    storage = get_event_storage()
    represented = sum(dst.unique().numel() for _, dst in object_indices)
    objects = sum(len(t['labels']) for t in targets)
    storage.put_scalar('multiple_proposals/matched_queries', sum(len(src) for src, _ in indices) / len(targets))
    storage.put_scalar('multiple_proposals/objects_without_match', (objects - represented) / len(targets))
    storage.put_scalar('multiple_proposals/queries_per_represented_object',
                       sum(len(src) for src, _ in indices) / max(1, represented))
    if min_iou >= 0:
        storage.put_scalar('multiple_proposals/filtered_queries',
                           (before_filter - sum(len(src) for src, _ in indices)) / len(targets))
    return losses
