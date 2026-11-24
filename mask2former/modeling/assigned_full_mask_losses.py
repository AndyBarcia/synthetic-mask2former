"""Exact full-resolution mask losses for explicit, filtered query/GT pairs."""
import torch

class _FullAssignedLoss(torch.autograd.Function):
    """Use the existing exact full-resolution CUDA kernels with custom matches."""
    @staticmethod
    def forward(ctx, logits, data, indices, costs):
        if costs is None:
            costs = full_assigned_costs(logits, data)
        _, bce, dice, total, fg, types, masks = costs
        counts = torch.tensor([len(q) for q, _ in indices], device=logits.device, dtype=torch.long)
        maximum = max(1, max((len(q) for q, _ in indices), default=0))
        queries = torch.full((len(indices), maximum), -1, device=logits.device, dtype=torch.long)
        objects = torch.full_like(queries, -1)
        bce_loss = logits.new_zeros(())
        dice_loss = logits.new_zeros(())
        for image, (q, g) in enumerate(indices):
            queries[image, :len(q)] = q
            objects[image, :len(g)] = g
            bce_loss += bce[image, q, g].sum()
            dice_loss += dice[image, q, g].sum()
        ctx.save_for_backward(logits, total, types, masks, queries, objects, counts, dice, fg)
        ctx.scale = data.target_scale
        return bce_loss, dice_loss

    @staticmethod
    def backward(ctx, grad_bce, grad_dice):
        from mask_losses import _cuda
        logits, total, types, masks, q, g, counts, dice, fg = ctx.saved_tensors
        backward_fn = (_cuda.hungarian_full_matched_loss_backward_8x if ctx.scale == 8
                       else _cuda.hungarian_full_matched_loss_backward)
        gradient = backward_fn(logits.contiguous(), total, types, masks, q, g, counts,
                               dice, fg, logits.new_ones(()), float(grad_bce), float(grad_dice), 1.)
        return gradient, None, None, None

def assigned_full_losses(outputs, metadata, indices, costs=None):
    with torch.autocast(device_type='cuda', enabled=False):
        return _FullAssignedLoss.apply(outputs['pred_masks'].float().contiguous(), metadata, indices, costs)


@torch.no_grad()
def full_assigned_costs(logits, data, bce_weight=1., dice_weight=1.):
    from .full_mask_losses import cuda_backend
    cuda_backend()
    from mask_losses import _cuda
    cost_fn = (_cuda.hungarian_full_costs_from_logits_and_target_cells_8x
           if data.target_scale == 8 else _cuda.hungarian_full_costs_from_logits_and_target_cells)
    return cost_fn(
        logits.contiguous(), data.gt_counts, data.gt_fg_count, data.cell_types,
        data.cell_masks, data.run_offsets, data.run_counts, data.run_y,
        data.run_x_begin, data.run_x_end, data.mixed_offsets, data.mixed_counts,
        data.mixed_cells, data.mixed_masks, data.any_gt_fg, bce_weight, dice_weight, 1.)


@torch.no_grad()
def repeated_full_matching(matcher, outputs, targets, metadata, copies):
    """Compute unique-GT costs once, expand slots only for the CPU assignment.

    Keep the CUDA forward intermediates for filtered loss backward, avoiding a
    second full cost evaluation and k identical evaluations of every GT mask.
    """
    from scipy.optimize import linear_sum_assignment
    from .full_mask_losses import classification_matching_cost
    with torch.autocast(device_type='cuda', enabled=False):
        costs = full_assigned_costs(outputs['pred_masks'].float().contiguous(), metadata,
                                    matcher.cost_mask, matcher.cost_dice)
        matching = costs[0]
        matching = matching + classification_matching_cost(matcher, outputs, targets)
        # Transfer the whole batch once rather than synchronizing for each image.
        cpu_cost = matching.repeat_interleave(copies, dim=-1).cpu()
    indices = []
    for image, target in enumerate(targets):
        q, g = linear_sum_assignment(cpu_cost[image, :, :len(target['labels']) * copies])
        indices.append((torch.as_tensor(q, device=matching.device),
                        torch.as_tensor(g, device=matching.device)))
    return indices, costs
