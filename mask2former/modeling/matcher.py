# Copyright (c) Facebook, Inc. and its affiliates.
# Modified by Bowen Cheng from https://github.com/facebookresearch/detr/blob/master/models/matcher.py
"""
Modules to compute the matching cost and solve the corresponding LSAP.
"""
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.amp import autocast

from detectron2.projects.point_rend.point_features import point_sample
from .utils import compute_mask_block_counts


def batch_dice_loss(inputs: torch.Tensor, targets: torch.Tensor):
    """
    Compute the DICE loss, similar to generalized IOU for masks
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    """
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)
    numerator = 2 * torch.einsum("nc,mc->nm", inputs, targets)
    denominator = inputs.sum(-1)[:, None] + targets.sum(-1)[None, :]
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss


batch_dice_loss_jit = torch.jit.script(
    batch_dice_loss
)  # type: torch.jit.ScriptModule


@torch.no_grad()
def dynamic_k_assignment(cost, ious, candidate_topk=10):
    """SimOTA selection for (query, original GT) matrices, without box priors.

    Each GT requests floor(sum(top-k mask IoUs)), at least one query.
    Conflicting queries go to their globally cheapest GT, as in YOLOX.
    Conflicts can leave objects unrepresented; do not silently add matches.
    """
    if candidate_topk < 1:
        raise ValueError("DYNAMIC_K_TOPK must be positive")
    if cost.shape != ious.shape or cost.ndim != 2:
        raise ValueError("Cost and IoUs must have the same (query, GT) shape")
    queries, objects = cost.shape
    if not queries or not objects:
        empty = torch.empty(0, dtype=torch.int64)
        return empty, empty.clone()
    counts = ious.topk(min(candidate_topk, queries), dim=0).values.sum(0).long().clamp(min=1)
    matching = torch.zeros_like(cost, dtype=torch.bool)
    for obj in range(objects):
        selected = cost[:, obj].topk(int(counts[obj]), largest=False).indices
        matching[selected, obj] = True
    conflicts = matching.sum(1) > 1
    if conflicts.any():
        winners = cost[conflicts].argmin(1)
        matching[conflicts] = False
        matching[conflicts, winners] = True
    src, dst = matching.nonzero(as_tuple=True)
    return src.cpu(), dst.cpu()


@torch.no_grad()
def pairwise_binary_mask_iou(logits, targets):
    """IoU of thresholded bilinear-upsampled masks at padded GT resolution."""
    predicted = F.interpolate(logits.float()[:, None], size=targets.shape[-2:],
                              mode="bilinear", align_corners=False)[:, 0] > 0
    predicted = predicted.flatten(1).float()
    truth = targets.flatten(1).float()
    with autocast(logits.device.type, enabled=False):
        intersection = predicted @ truth.T
        union = predicted.sum(1)[:, None] + truth.sum(1)[None] - intersection
        return intersection / union.clamp_min(1)


def batch_sigmoid_ce_loss(inputs: torch.Tensor, targets: torch.Tensor):
    """
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    Returns:
        Loss tensor
    """
    hw = inputs.shape[1]

    pos = F.binary_cross_entropy_with_logits(
        inputs, torch.ones_like(inputs), reduction="none"
    )
    neg = F.binary_cross_entropy_with_logits(
        inputs, torch.zeros_like(inputs), reduction="none"
    )

    loss = torch.einsum("nc,mc->nm", pos, targets) + torch.einsum(
        "nc,mc->nm", neg, (1 - targets)
    )

    return loss / hw


batch_sigmoid_ce_loss_jit = torch.jit.script(
    batch_sigmoid_ce_loss
)  # type: torch.jit.ScriptModule


def batch_block_sigmoid_ce_loss(
    logits: torch.Tensor,
    positive_counts: torch.Tensor,
    block_area: int,
    target_area: int,
):
    """Pairwise BCE cost computed exactly from target counts per logit block."""
    constant = block_area * F.softplus(logits).sum(1)
    positive_term = torch.einsum("qc,mc->qm", logits, positive_counts)
    return (constant[:, None] - positive_term) / target_area


def batch_block_dice_loss(
    logits: torch.Tensor, positive_counts: torch.Tensor, block_area: int
):
    """Pairwise dense Dice cost computed from target counts per logit block."""
    probabilities = logits.sigmoid()
    numerator = 2 * torch.einsum("qc,mc->qm", probabilities, positive_counts)
    denominator = (
        block_area * probabilities.sum(1)[:, None]
        + positive_counts.sum(1)[None, :]
    )
    return 1 - (numerator + 1) / (denominator + 1)


class HungarianMatcher(nn.Module):
    """This class computes an assignment between the targets and the predictions of the network

    For efficiency reasons, the targets don't include the no_object. Because of this, in general,
    there are more predictions than targets. In this case, we do a 1-to-1 matching of the best predictions,
    while the others are un-matched (and thus treated as non-objects).
    """

    def __init__(self, cost_class: float = 1, cost_mask: float = 1,
                 cost_dice: float = 1, num_points: int = 0,
                 mask_loss_type: str = "point", cost_query_bias: float = 1):
        """Creates the matcher

        Params:
            cost_class: This is the relative weight of the classification error in the matching cost
            cost_mask: This is the relative weight of the focal loss of the binary mask in the matching cost
            cost_dice: This is the relative weight of the dice loss of the binary mask in the matching cost
        """
        super().__init__()
        self.cost_class = cost_class
        self.cost_mask = cost_mask
        self.cost_dice = cost_dice
        self.cost_query_bias = cost_query_bias

        assert cost_class != 0 or cost_mask != 0 or cost_dice != 0, "all costs cant be 0"

        self.num_points = num_points
        if mask_loss_type not in {"point", "block"}:
            raise ValueError(
                f"mask_loss_type must be 'point' or 'block', got {mask_loss_type!r}"
            )
        self.mask_loss_type = mask_loss_type

    @torch.no_grad()
    def memory_efficient_forward(self, outputs, targets):
        """More memory-friendly matching"""
        bs, num_queries = outputs["pred_logits"].shape[:2]

        indices = []

        # Iterate through batch size
        for b in range(bs):

            # The final logit is the unused legacy background channel.
            logits = outputs["pred_logits"][b]
            use_bg = (getattr(self, "standard_classification", False)
                      and not getattr(self, "no_background_class", False))
            out_prob = logits.softmax(-1)[:, :-1] if use_bg else logits[:, :-1].softmax(-1)
            tgt_ids = targets[b]["labels"]

            if tgt_ids.numel() == 0:
                indices.append(([], []))
                continue

            # Compute the classification cost. Contrary to the loss, we don't use the NLL,
            # but approximate it in 1 - proba[target class].
            # The 1 is a constant that doesn't change the matching, it can be ommitted.
            cost_class = -out_prob[:, tgt_ids]
            num_objects = targets[b].get("num_object_targets", len(tgt_ids))
            # Union targets participate in one-to-one mask matching only.
            cost_class[:, num_objects:] = 0

            out_mask = outputs["pred_masks"][b]  # [num_queries, H_pred, W_pred]
            # gt masks are already padded when preparing target
            tgt_mask = targets[b]["masks"].to(out_mask)
            dynamic = getattr(self, "proposal_assignment", "hungarian") == "dynamic_k"
            if dynamic:
                mask_ious = pairwise_binary_mask_iou(out_mask, tgt_mask)

            if self.mask_loss_type == "block":
                positive_counts, block_area, target_h, target_w = compute_mask_block_counts(
                    tgt_mask, out_mask.shape[-2:]
                )
                out_mask = out_mask.flatten(1).float()
                positive_counts = positive_counts.to(out_mask)
                with autocast("cuda", enabled=False):
                    cost_mask = batch_block_sigmoid_ce_loss(
                        out_mask, positive_counts, block_area, target_h * target_w
                    )
                    cost_dice = batch_block_dice_loss(
                        out_mask, positive_counts, block_area
                    )
            else:
                out_mask = out_mask[:, None]
                tgt_mask = tgt_mask[:, None]
                # all masks share the same set of points for efficient matching!
                point_coords = torch.rand(1, self.num_points, 2, device=out_mask.device)
                # get gt labels
                tgt_mask = point_sample(
                    tgt_mask,
                    point_coords.repeat(tgt_mask.shape[0], 1, 1),
                    align_corners=False,
                ).squeeze(1)

                out_mask = point_sample(
                    out_mask,
                    point_coords.repeat(out_mask.shape[0], 1, 1),
                    align_corners=False,
                ).squeeze(1)

                with autocast("cuda", enabled=False):
                    out_mask = out_mask.float()
                    tgt_mask = tgt_mask.float()
                    # Compute the focal loss between masks
                    cost_mask = batch_sigmoid_ce_loss_jit(out_mask, tgt_mask)

                    # Compute the dice loss between masks
                    cost_dice = batch_dice_loss_jit(out_mask, tgt_mask)
            
            # Final cost matrix
            C = (
                self.cost_mask * cost_mask
                + self.cost_class * cost_class
                + self.cost_dice * cost_dice
            )
            # GT-conditioned logits are (GT, Q); matching costs are (Q, GT).
            if "gt_query_bias_logits" in outputs:
                query_bias_cost = -outputs["gt_query_bias_logits"][b].float().sigmoid().T
                C[:, :num_objects] += self.cost_query_bias * query_bias_cost
            elif "query_bias_logits" in outputs:
                query_bias_cost = -outputs["query_bias_logits"][b].float().sigmoid()
                C[:, :num_objects] += self.cost_query_bias * query_bias_cost[:, None]
            C = C.reshape(num_queries, -1)
            if dynamic:
                indices.append(dynamic_k_assignment(C, mask_ious, self.dynamic_k_topk))
            else:
                indices.append(linear_sum_assignment(C.cpu()))

        return [
            (torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64))
            for i, j in indices
        ]

    @torch.no_grad()
    def forward(self, outputs, targets):
        """Performs the matching

        Params:
            outputs: This is a dict that contains at least these entries:
                 "pred_logits": Tensor of dim [batch_size, num_queries, num_classes] with the classification logits
                 "pred_masks": Tensor of dim [batch_size, num_queries, H_pred, W_pred] with the predicted masks

            targets: This is a list of targets (len(targets) = batch_size), where each target is a dict containing:
                 "labels": Tensor of dim [num_target_boxes] (where num_target_boxes is the number of ground-truth
                           objects in the target) containing the class labels
                 "masks": Tensor of dim [num_target_boxes, H_gt, W_gt] containing the target masks

        Returns:
            A list of size batch_size, containing tuples of (index_i, index_j) where:
                - index_i is the indices of the selected predictions (in order)
                - index_j is the indices of the corresponding selected targets (in order)
            For each batch element, it holds:
                len(index_i) = len(index_j) = min(num_queries, num_target_boxes)
        """
        return self.memory_efficient_forward(outputs, targets)

    def __repr__(self, _repr_indent=4):
        head = "Matcher " + self.__class__.__name__
        body = [
            "cost_class: {}".format(self.cost_class),
            "cost_mask: {}".format(self.cost_mask),
            "cost_dice: {}".format(self.cost_dice),
            "cost_query_bias: {}".format(self.cost_query_bias),
            "mask_loss_type: {}".format(self.mask_loss_type),
        ]
        lines = [head] + [" " * _repr_indent + line for line in body]
        return "\n".join(lines)
