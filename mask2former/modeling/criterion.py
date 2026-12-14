# Copyright (c) Facebook, Inc. and its affiliates.
# Modified by Bowen Cheng from https://github.com/facebookresearch/detr/blob/master/models/detr.py
"""
MaskFormer criterion.
"""
import logging
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from torch import nn

from detectron2.utils.comm import get_world_size
from detectron2.projects.point_rend.point_features import (
    get_uncertain_point_coords_with_randomness,
    point_sample,
)

from ..utils.misc import is_dist_avail_and_initialized, nested_tensor_from_tensor_list
from ..utils.rl_logging import record_best_of_n_diagnostics, record_rl_diagnostics, record_batch_pq_diagnostics
from .utils import compute_mask_block_counts
from .selected_panoptic_supervision import selected_segments, segment_predictions
from .panoptic_paint import score_panoptic_masks, paint_panoptic_masks


@torch.no_grad()
def batch_pq_counterfactual_rewards(stats, batch_size, metric="pq"):
    """Replace one greedy image at a time in the distributed batch's PQ totals.

    Multiplication by global batch size compensates for the mean policy loss.
    Other images remain independent of this image's sampled actions.
    """
    if metric not in ("pq", "rq"):
        raise ValueError(f"Unknown batch reward metric: {metric}")
    stats = stats.reshape(-1, batch_size, stats.shape[-2], 4).double()
    greedy = stats[-1]
    total = greedy.sum(0)
    world_size = 1
    if is_dist_avail_and_initialized():
        torch.distributed.all_reduce(total)
        world_size = torch.distributed.get_world_size()

    def pq(values):
        iou, tp, fp, fn = values.unbind(-1)
        denominator = tp + 0.5 * (fp + fn)
        active = denominator > 0
        numerator = tp if metric == "rq" else iou
        return (numerator / denominator.clamp_min(1)).sum(-1) / active.sum(-1).clamp_min(1)

    baseline = pq(total)
    replacement = total[None, None] - greedy[None] + stats[:-1]
    rewards = (pq(replacement) - baseline) * (batch_size * world_size)
    return rewards.float(), torch.zeros(batch_size, device=stats.device)


def dice_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        num_masks: float,
    ):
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
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / num_masks


dice_loss_jit = torch.jit.script(
    dice_loss
)  # type: torch.jit.ScriptModule


def sigmoid_ce_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        num_masks: float,
    ):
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
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")

    return loss.mean(1).sum() / num_masks


sigmoid_ce_loss_jit = torch.jit.script(
    sigmoid_ce_loss
)  # type: torch.jit.ScriptModule


def calculate_uncertainty(logits):
    """
    We estimate uncerainty as L1 distance between 0.0 and the logit prediction in 'logits' for the
        foreground class in `classes`.
    Args:
        logits (Tensor): A tensor of shape (R, 1, ...) for class-specific or
            class-agnostic, where R is the total number of predicted masks in all images and C is
            the number of foreground classes. The values are logits.
    Returns:
        scores (Tensor): A tensor of shape (R, 1, ...) that contains uncertainty scores with
            the most uncertain locations having the highest uncertainty score.
    """
    assert logits.shape[1] == 1
    gt_class_logits = logits.clone()
    return -(torch.abs(gt_class_logits))


def rloo_self_critical_loss(sampled_rewards, greedy_rewards, log_probabilities):
    """Leave-one-out policy gradient, with greedy reward as one baseline member.

    Tensors have shapes [rollouts, images], [images], and [rollouts, images].
    """
    if sampled_rewards.shape != log_probabilities.shape or sampled_rewards.ndim != 2:
        raise ValueError("sampled rewards and log probabilities must have shape [K, batch]")
    if greedy_rewards.shape != sampled_rewards.shape[1:]:
        raise ValueError("greedy rewards must have shape [batch]")
    k = sampled_rewards.shape[0]
    if k < 1:
        raise ValueError("at least one sampled rollout is required")
    baseline = (greedy_rewards.unsqueeze(0) + sampled_rewards.sum(0, keepdim=True)
                - sampled_rewards) / k
    advantage = sampled_rewards - baseline.detach()
    return -(advantage * log_probabilities).mean(), advantage


def scst_loss(sampled_rewards, greedy_rewards, log_probabilities):
    """Use the greedy reward as the baseline for every sampled rollout."""
    if sampled_rewards.shape != log_probabilities.shape or sampled_rewards.ndim != 2:
        raise ValueError("sampled rewards and log probabilities must have shape [K, batch]")
    if greedy_rewards.shape != sampled_rewards.shape[1:]:
        raise ValueError("greedy rewards must have shape [batch]")
    if sampled_rewards.shape[0] < 1:
        raise ValueError("at least one sampled rollout is required")
    advantage = sampled_rewards - greedy_rewards.detach().unsqueeze(0)
    return -(advantage * log_probabilities).mean(), advantage


def select_best_of_n(sampled_rewards, greedy_rewards, trajectories):
    """Select one sampled trajectory per image and mark strict greedy wins."""
    if sampled_rewards.ndim != 2 or greedy_rewards.shape != sampled_rewards.shape[1:]:
        raise ValueError("rewards must have shapes [K, batch] and [batch]")
    k, batch_size = sampled_rewards.shape
    if len(trajectories) != k * batch_size:
        raise ValueError("trajectories must contain K batches in sample-major order")
    best_rewards, best_indices = sampled_rewards.max(0)
    best_trajectories = [
        trajectories[index * batch_size + image]
        for image, index in enumerate(best_indices.tolist())
    ]
    return best_trajectories, best_rewards, best_rewards > greedy_rewards


class SetCriterion(nn.Module):
    """This class computes the loss for DETR.
    The process happens in two steps:
        1) we compute hungarian assignment between ground truth boxes and the outputs of the model
        2) we supervise each pair of matched ground-truth / prediction (supervise class and box)
    """

    def __init__(self, num_classes, matcher, weight_dict, eos_coef, losses,
                 num_points, oversample_ratio, importance_sample_ratio,
                 mask_loss_type="point", object_decoder=None, object_rl_weight=0.0,
                 object_rl_max_steps=101, object_rl_reward_size=0,
                 object_rl_num_samples=4, object_rl_train_eof=True,
                 object_rl_baseline="rloo_greedy", object_rl_objective="policy_gradient",
                 fused_thing_masks=False, thing_class_ids=(), object_rl_reward="image_pq"):
        """Create the criterion.
        Parameters:
            num_classes: number of object categories, omitting the special no-object category
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            eos_coef: relative weight applied to unmatched queries in the query-bias loss
            losses: list of all the losses to be applied. See get_loss for list of available losses.
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        self.losses = losses
        self.fused_thing_masks = fused_thing_masks
        self.thing_class_ids = tuple(thing_class_ids)
        self.object_decoder = object_decoder
        if object_rl_reward not in ("image_pq", "batch_pq", "batch_rq"):
            raise ValueError("OBJECT_RL_REWARD must be image_pq, batch_pq, or batch_rq")
        self.object_rl_reward = object_rl_reward
        self.object_rl_weight = object_rl_weight
        self.object_rl_max_steps = object_rl_max_steps
        if object_rl_num_samples < 1:
            raise ValueError("OBJECT_RL_NUM_SAMPLES must be at least one")
        self.object_rl_num_samples = object_rl_num_samples
        if object_rl_baseline not in ("rloo_greedy", "scst"):
            raise ValueError("OBJECT_RL_BASELINE must be 'rloo_greedy' or 'scst'")
        self.object_rl_baseline = object_rl_baseline
        if object_rl_objective not in ("policy_gradient", "best_of_n_ft", "best_of_n_set"):
            raise ValueError(
                "OBJECT_RL_OBJECTIVE must be 'policy_gradient', 'best_of_n_ft', "
                "or 'best_of_n_set'"
            )
        self.object_rl_objective = object_rl_objective
        if object_rl_objective in ("best_of_n_ft", "best_of_n_set") and not object_rl_train_eof:
            raise ValueError("Best-of-N fine-tuning requires EOF training")
        if (object_rl_weight > 0 and not object_rl_train_eof
                and getattr(object_decoder, "collapse_masks", False)):
            raise ValueError("Fixed-set RL requires OBJECT_DEC_COLLAPSE_MASKS=False")
        self.object_rl_train_eof = object_rl_train_eof
        if object_rl_weight > 0 and object_rl_train_eof:
            if object_decoder is None:
                raise ValueError("EOF training requires an object decoder")
            if object_rl_max_steps < object_decoder.num_queries + 1:
                raise ValueError("EOF training requires OBJECT_RL_MAX_STEPS >= num_queries + 1")
        if object_rl_reward_size < 0:
            raise ValueError("OBJECT_RL_REWARD_SIZE must be nonnegative")
        self.object_rl_reward_size = object_rl_reward_size
        # pointwise mask loss parameters
        self.num_points = num_points
        self.oversample_ratio = oversample_ratio
        self.importance_sample_ratio = importance_sample_ratio
        if mask_loss_type not in {"point", "block"}:
            raise ValueError(
                f"MASK_LOSS_TYPE must be 'point' or 'block', got {mask_loss_type!r}"
            )
        self.mask_loss_type = mask_loss_type

    def loss_labels(self, outputs, targets, indices, num_masks):
        """Classify queries, optionally including standard no-object targets."""
        if (getattr(self, "standard_classification", False)
                and not getattr(self, "no_background_class", False)):
            logits = outputs["pred_logits"].float()
            classes = torch.full(logits.shape[:2], self.num_classes,
                                 dtype=torch.long, device=logits.device)
            idx = self._get_src_permutation_idx(indices)
            classes[idx] = torch.cat([t["labels"][j] for t, (_, j) in zip(targets, indices)])
            weights = logits.new_ones(self.num_classes + 1)
            weights[-1] = self.eos_coef
            if classes.numel() == 0:
                return {"loss_ce": logits.sum() * 0.0}
            return {"loss_ce": F.cross_entropy(logits.transpose(1, 2), classes, weight=weights)}
        assert "pred_logits" in outputs
        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        # Keep the legacy output shape for checkpoint compatibility, but never
        # normalize over or train its final (background) logit.
        src_logits = outputs["pred_logits"][idx][..., :self.num_classes].float()
        if src_logits.shape[0] == 0:
            return {"loss_ce": src_logits.sum()}
        return {"loss_ce": F.cross_entropy(src_logits, target_classes_o)}

    @torch.no_grad()
    def quality_targets(self, outputs, targets):
        """Best same-class mask IoU for every query, independent of assignment."""
        masks = outputs["pred_masks"]
        classes = outputs["pred_logits"][..., :self.num_classes].argmax(-1)
        quality = torch.zeros_like(outputs["pred_ious"], dtype=torch.float32)
        with torch.autocast(device_type=masks.device.type, enabled=False):
            for b, target in enumerate(targets):
                if not len(target["labels"]):
                    continue
                truth = F.interpolate(target["masks"][:, None].float(), size=masks.shape[-2:],
                                      mode="bilinear", align_corners=False)[:, 0]
                gt = (truth > 0.5).flatten(1).float()
                pred = (masks[b] > 0).flatten(1).float()
                intersection = pred @ gt.T
                union = pred.sum(1, keepdim=True) + gt.sum(1) - intersection
                same = classes[b, :, None] == target["labels"][None, :]
                quality[b] = ((intersection / union.clamp_min(1)) * same).amax(1)
        return (quality > 0.5).float() if self.iou_head_binary else quality

    def loss_iou(self, outputs, targets, indices, num_masks):
        loss = F.binary_cross_entropy_with_logits(
            outputs["pred_ious"].float(), self.quality_targets(outputs, targets))
        return {"loss_iou": loss}


    def loss_query_bias(self, outputs, targets, indices, num_masks):
        """Supervise matched GT/query pairs as positives, other pairs as negatives."""
        if "gt_query_bias_logits" in outputs:
            numerator = outputs["pred_logits"].sum() * 0.0
            denominator = numerator.detach().clone()
            for logits, (src_indices, gt_indices) in zip(
                outputs["gt_query_bias_logits"], indices
            ):
                logits = logits.float()
                target = torch.zeros_like(logits)
                target[gt_indices, src_indices] = 1.0
                weights = torch.where(target.bool(), 1.0, self.eos_coef)
                numerator = numerator + (
                    F.binary_cross_entropy_with_logits(logits, target, reduction="none")
                    * weights
                ).sum()
                denominator = denominator + weights.sum()
            return {"loss_query_bias": numerator / denominator.clamp_min(1.0)}

        assert "query_bias_logits" in outputs
        logits = outputs["query_bias_logits"].float()
        target = torch.zeros_like(logits)
        for batch_index, (src_indices, _) in enumerate(indices):
            target[batch_index, src_indices] = 1.0

        loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        weights = torch.where(target.bool(), 1.0, self.eos_coef)
        return {"loss_query_bias": (loss * weights).sum() / weights.sum().clamp_min(1.0)}

    def loss_object_decoder(self, outputs, indices, targets=None):
        """Teacher-force the best-PQ permutation, or legacy random prefix trees."""
        if getattr(self, "object_pretrain_loss", "softmax") == "bce_iou":
            return self.loss_object_decoder_bce_iou(outputs, indices, targets)
        embeddings = outputs["mask_embeddings"]
        num_queries = embeddings.shape[1]
        k = getattr(self, "object_pretrain_best_of_k", 0)
        teacher_orders = teacher_pq = None
        if k:
            from .teacher_permutations import generate_permutations, select_best_permutations
            candidate_orders = generate_permutations(indices, k, embeddings.device)
            candidate_pq = self.object_reward(candidate_orders, outputs, targets).reshape(k, -1)
            best_orders = select_best_permutations(candidate_orders, candidate_pq)
            paths_per_image = [[order] for order in best_orders]
            teacher_orders = best_orders
            teacher_pq = candidate_pq.max(0, keepdim=True).values
        else:
            paths_per_image = []
            for src_indices, _ in indices:
                src_indices = src_indices.to(embeddings.device)
                ordered = src_indices[torch.randperm(len(src_indices), device=embeddings.device)]
                # Keep at least two suffix objects when possible, so branching can
                # change the order. Empty and singleton scenes remain valid paths.
                split = int(torch.randint(max(len(ordered) - 1, 1), (), device=embeddings.device))
                prefix, suffix = ordered[:split], ordered[split:]
                paths = [ordered.tolist()]
                for _ in range(self.object_decoder.prefix_tree_branches - 1):
                    permutation = torch.randperm(len(suffix), device=embeddings.device)
                    paths.append(torch.cat((prefix, suffix[permutation])).tolist())
                paths_per_image.append(paths)
        previous, positions, ancestors, weights = self.object_decoder.pack_prefix_trees(
            paths_per_image, num_queries, embeddings.device
        )
        image_regions = self.object_decoder.prepare_regions(
            outputs["pred_masks"], outputs["object_decoder_image_sizes"]
        )
        vocabulary_exclusions = self.object_decoder.prepare_vocabulary_exclusions(
            outputs["pred_masks"]
        )
        logits = self.object_decoder(
            embeddings, outputs["object_decoder_image_features"], image_regions, previous,
            vocabulary_exclusions, positions=positions, ancestors=ancestors,
        )
        loss = -(F.log_softmax(logits.float(), dim=-1) * weights).sum() / weights.sum()
        losses = {"loss_object_decoder": loss}
        if getattr(self, "sequence_judge", None) is not None:
            orders = teacher_orders if teacher_orders is not None else [
                paths_per_image[i][branch]
                for branch in range(self.object_decoder.prefix_tree_branches)
                for i in range(len(paths_per_image))]
            losses.update(self.loss_sequence_judge(outputs, targets, orders, pq=teacher_pq))
        return losses

    def loss_object_decoder_bce_iou(self, outputs, indices, targets):
        from .iou_teacher import build_iou_teacher
        previous, quality, eof, valid = build_iou_teacher(
            outputs["pred_masks"], indices, targets,
            class_logits=outputs.get("pred_logits"),
            class_aware=getattr(self, "object_bce_class_aware", False))
        decoder = self.object_decoder
        regions = decoder.prepare_regions(outputs["pred_masks"], outputs["object_decoder_image_sizes"])
        exclusions = decoder.prepare_vocabulary_exclusions(outputs["pred_masks"])
        logits = decoder(outputs["mask_embeddings"], outputs["object_decoder_image_features"],
                         regions, previous, exclusions).float()
        mask_loss = F.binary_cross_entropy_with_logits(logits[..., :-1], quality, reduction="none").mean(-1)
        eof_loss = F.binary_cross_entropy_with_logits(logits[..., -1], eof, reduction="none")
        denominator = valid.sum().clamp_min(1)
        return {"loss_object_decoder": (mask_loss * valid).sum() / denominator,
                "loss_object_eof": (eof_loss * valid).sum() / denominator}

    def loss_mask_kernel_rl(self, outputs, targets):
        from .learned_mask_kernel import frozen_kernel_rollout
        from detectron2.utils.events import get_event_storage
        kernel = self.mask_kernel(outputs["mask_embeddings"], outputs["pred_logits"], outputs["pred_masks"])
        inputs = (outputs["mask_embeddings"], outputs["object_decoder_image_features"],
                  outputs["pred_masks"], outputs["object_decoder_image_sizes"])
        k, batch = self.object_rl_num_samples, kernel.shape[0]
        sampled, log_probability = frozen_kernel_rollout(
            self.object_decoder, self._repeat_policy_inputs(inputs, k), kernel.repeat(k, 1, 1), sample=True)
        with torch.no_grad():
            greedy, _ = frozen_kernel_rollout(self.object_decoder, inputs, kernel.detach(), sample=False)
            pq = self.object_reward(sampled + greedy, outputs, targets)
            sampled_pq, greedy_pq = pq[:-batch].reshape(k, batch), pq[-batch:]
        loss, advantage = rloo_self_critical_loss(sampled_pq, greedy_pq, log_probability.reshape(k, batch))
        sampled_lengths = kernel.new_tensor([len(order) for order in sampled]).reshape(k, batch)
        greedy_lengths = kernel.new_tensor([len(order) for order in greedy])
        record_rl_diagnostics(sampled_pq, greedy_pq, advantage,
                              log_probability.reshape(k, batch), loss,
                              sampled_lengths=sampled_lengths, greedy_lengths=greedy_lengths,
                              reward_mode="image_pq")
        storage = get_event_storage()
        off_diagonal = kernel.masked_fill(torch.eye(kernel.shape[1], device=kernel.device, dtype=torch.bool)[None], 0.)
        storage.put_scalar("kernel/mean_sample_pq", sampled_pq.mean().item() * 100)
        storage.put_scalar("kernel/mean_greedy_pq", greedy_pq.mean().item() * 100)
        storage.put_scalar("kernel/mean_off_diagonal", off_diagonal.mean().item())
        storage.put_scalar("rl/kernel/mean_off_diagonal", off_diagonal.mean().item())
        storage.put_scalar("rl/kernel/max_off_diagonal", off_diagonal.max().item())
        supported = off_diagonal > 0
        storage.put_scalar("rl/kernel/mean_supported_similarity",
                           off_diagonal.sum().item() / max(1, supported.sum().item()))
        storage.put_scalar("kernel/sample_masks", sum(map(len, sampled)) / len(sampled))
        storage.put_scalar("kernel/greedy_masks", sum(map(len, greedy)) / len(greedy))
        return {"loss_mask_kernel_rl": loss}

    def loss_frozen_sequence_judge(self, outputs, targets):
        """Train the judge on four sampled sequences and the greedy candidate."""
        with torch.no_grad():
            inputs = (outputs["mask_embeddings"], outputs["object_decoder_image_features"],
                      outputs["pred_masks"], outputs["object_decoder_image_sizes"])
            repeated = self._repeat_policy_inputs(inputs, self.object_rl_num_samples)
            orders, _ = self.object_decoder.rollout(
                *repeated, sample=True, max_steps=self.object_rl_max_steps)
            greedy = self.object_decoder.generate(*inputs)
            orders.extend([order.tolist() for order, _, _ in greedy])
        losses = self.loss_sequence_judge(outputs, targets, orders)
        return {key: value * self.weight_dict[key] for key, value in losses.items()}

    def loss_sequence_judge(self, outputs, targets, orders, pq=None):
        from .sequence_judge import judge_loss
        judge = getattr(self, "sequence_judge", None)
        if judge is None:
            return {}
        batch = outputs["pred_masks"].shape[0]
        with torch.no_grad():
            repeats = len(orders) // batch
            queries = outputs["pred_masks"].shape[1]
            selection = outputs["pred_masks"].new_zeros((len(orders), queries), dtype=torch.float32)
            for start in range(0, repeats, 4):
                count = min(4, repeats - start)
                inputs = self._repeat_policy_inputs((
                    outputs["mask_embeddings"].detach(),
                    [f.detach() for f in outputs["object_decoder_image_features"]],
                    outputs["pred_masks"].detach(), outputs["object_decoder_image_sizes"]), count)
                chunk = orders[start * batch:(start + count) * batch]
                probabilities = self.object_decoder.autoregressive_log_probability(
                    *inputs, [list(order) + [queries] for order in chunk],
                    return_token_probabilities=True)
                for i, order in enumerate(chunk):
                    for step, query in enumerate(order):
                        selection[start * batch + i, query] = probabilities[i, step]
        image_options = ({"image_features": outputs["object_decoder_image_features"]}
                         if getattr(judge, "image_attention", False) else {})
        scores = judge(outputs["query_bias_features"], outputs["pred_masks"],
                       outputs["pred_logits"], orders, self.thing_class_ids,
                       selection,
                       reverse=self.object_rl_paint_order == "reverse", **image_options).reshape(-1, batch)
        if pq is None:
            pq = self.object_reward(orders, outputs, targets).reshape_as(scores)
        return {"loss_sequence_judge": judge_loss(scores, pq)}

    @torch.no_grad()
    def object_reward(self, orders, outputs, targets, *, return_stats=False):
        """Per-image PQ rewards via the submodule's stateless batched API.

        Training targets share padded image dimensions and are scored together.
        Preserve reward resolution, stuff merging and painting order.
        """
        submodule = str(Path(__file__).resolve().parents[2] / "panoptic-evaluator")
        if submodule not in sys.path:
            sys.path.insert(0, submodule)
        from panoptic_evaluator import PanopticBatch, panoptic_quality

        device = outputs["pred_masks"].device
        if not orders:
            return torch.empty(0, device=device, dtype=torch.float32)
        batch_size, num_queries = outputs["pred_masks"].shape[:2]
        if len(orders) % batch_size:
            raise ValueError("orders must contain whole batches in sample-major order")
        size = ((self.object_rl_reward_size,) * 2 if self.object_rl_reward_size
                else targets[0]["masks"].shape[-2:])
        score_assignment = getattr(self, "object_rl_pixel_assignment", "paint") == "score"
        mask_logits = F.interpolate(outputs["pred_masks"].float(), size=size,
                                    mode="bilinear", align_corners=False)
        masks = mask_logits > 0
        class_scores = outputs["pred_logits"].float().softmax(-1)[..., :-1].max(-1).values if score_assignment else None
        classes = outputs["pred_logits"][..., :-1].argmax(-1).to(torch.int32)

        # Only ragged target packing needs an image loop. Resize all GT masks once.
        counts = [len(target["labels"]) for target in targets]
        capacity = max(counts) + 1
        gt_labels = torch.full((batch_size, capacity), -1, device=device, dtype=torch.int32)
        gt_maps = torch.zeros((batch_size, *size), device=device, dtype=torch.int32)
        if sum(counts):
            resized = F.interpolate(torch.cat([t["masks"] for t in targets])[:, None].float(),
                                    size=size, mode="nearest")[:, 0] > 0
            for image, target_masks in enumerate(resized.split(counts)):
                count = counts[image]
                gt_labels[image, 1:count + 1] = targets[image]["labels"]
                if count:
                    ids = torch.arange(1, count + 1, device=device, dtype=torch.int32)
                    gt_maps[image] = (target_masks * ids[:, None, None]).amax(0)

        # A query's last occurrence wins, including repeated queries. Segment IDs
        # can be query IDs: PQ ignores unused slots. Reserve one additional slot
        # per stuff category; category 0 can be a thing (e.g. COCO person).
        paint_orders = [list(reversed(order)) if self.object_rl_paint_order == "reverse"
                        else list(order) for order in orders]
        steps = max(map(len, paint_orders))
        padded = torch.tensor([order + [num_queries] * (steps - len(order))
                               for order in paint_orders], device=device, dtype=torch.long)
        ranks = torch.zeros((len(orders), num_queries + 1), device=device, dtype=torch.long)
        if steps:
            ranks.scatter_reduce_(1, padded,
                                  torch.arange(1, steps + 1, device=device)[None].expand_as(padded),
                                  reduce="amax", include_self=True)
        isthing = torch.zeros(self.num_classes, device=device, dtype=torch.bool)
        isthing[list(self.thing_class_ids)] = True
        pred_labels = torch.cat((torch.full((batch_size, 1), -1, device=device, dtype=torch.int32),
                                 classes.masked_fill(~isthing[classes], -1),
                                 torch.arange(self.num_classes, device=device, dtype=torch.int32)
                                 .expand(batch_size, -1)), 1)
        # Bound the temporary [rollouts*images, queries, pixels] rank tensor.
        chunk_size = max(1, 16_000_000 // max(1, num_queries * size[0] * size[1]))
        rewards = []
        for start in range(0, len(orders), chunk_size):
            stop = min(start + chunk_size, len(orders))
            images = torch.arange(start, stop, device=device) % batch_size
            retained_threshold = getattr(self, "panoptic_min_retained_area", 0.0)
            if score_assignment or retained_threshold > 0:
                selected = padded[start:stop]
                valid = selected < num_queries
                query_ids = selected.clamp(max=num_queries - 1)
                selected_masks = mask_logits[images[:, None], query_ids]
                selected_labels = classes[images[:, None], query_ids].long()
                if score_assignment:
                    selected_scores = class_scores[images[:, None], query_ids]
                    painted, labels_table = score_panoptic_masks(
                        selected_masks, selected_labels, valid, isthing, selected_scores,
                        getattr(self, "object_rl_overlap_threshold", .8))
                else:
                    # padded already follows the configured painting direction.
                    painted, labels_table = paint_panoptic_masks(
                        selected_masks, selected_labels, valid, isthing,
                        min_retained_area=retained_threshold)
            else:
                winning_rank, query = (masks[images] * ranks[start:stop, :num_queries, None, None]).max(1)
                categories = classes[images].gather(1, query.flatten(1)).reshape_as(query)
                painted = torch.where(isthing[categories], query + 1,
                                      num_queries + 1 + categories)
                painted = painted.masked_fill(winning_rank == 0, 0).to(torch.int32)
                labels_table = pred_labels[images]
            rewards.append(panoptic_quality(
                PanopticBatch(painted, labels_table),
                PanopticBatch(gt_maps[images], gt_labels[images]),
                self.num_classes, validate=False, return_stats=return_stats,
            ).float())
        return torch.cat(rewards)

    @staticmethod
    def _repeat_policy_inputs(policy_inputs, repeats):
        """Pack rollout copies in sample-major order for decoding and scoring."""
        embeddings, features, masks, image_sizes = policy_inputs
        return (embeddings.repeat(repeats, 1, 1),
                [feature.repeat(repeats, 1, 1) for feature in features],
                masks.repeat(repeats, 1, 1, 1), image_sizes)

    def _policy_class_kwargs(self, outputs, repeats=1, selected=None):
        if not getattr(self.object_decoder, "collapse_masks", False):
            return {}
        classes = outputs["pred_logits"][..., :-1].detach().argmax(-1)
        if selected is not None:
            classes = classes[selected]
        return {"query_classes": classes.repeat(repeats, 1)}

    def _object_rollout_rewards(self, sampled, greedy, outputs, targets):
        """Reuse rendering inputs for all samples and the greedy baseline."""
        batch_size = outputs["pred_masks"].shape[0]
        if getattr(self, "object_rl_reward", "image_pq") == "image_pq":
            rewards = self.object_reward(sampled + greedy, outputs, targets)
            return rewards[:-batch_size].reshape(-1, batch_size), rewards[-batch_size:]
        stats = self.object_reward(sampled + greedy, outputs, targets, return_stats=True)
        record_batch_pq_diagnostics(stats, batch_size)
        metric = "rq" if self.object_rl_reward == "batch_rq" else "pq"
        return batch_pq_counterfactual_rewards(stats, batch_size, metric=metric)

    def _rl_input(self, value):
        """Keep upstream gradients in hybrid training; isolate decoder-only RL."""
        return value.detach() if getattr(self, "object_rl_detach_inputs", True) else value


    def loss_object_rl(self, outputs, targets):
        if hasattr(self.object_decoder, "batch_pq_rl_loss"):
            rl_loss = self.object_decoder.batch_pq_rl_loss(
                outputs, targets, self,
                k=self.object_rl_num_samples,
                max_steps=min(self.object_rl_max_steps, 30),
                detach_inputs=getattr(self, "object_rl_detach_inputs", False),
            )
            return {"loss_object_rl": rl_loss}
        if self.object_rl_objective in ("best_of_n_ft", "best_of_n_set"):
            return self.loss_object_best_of_n(outputs, targets)
        if self.object_rl_train_eof:
            return self.loss_object_rl_eof(outputs, targets)
        # Decoder-only RL detaches policy inputs; hybrid training preserves them.
        policy_inputs = (
            self._rl_input(outputs["mask_embeddings"]),
            [self._rl_input(feature) for feature in outputs["object_decoder_image_features"]],
            self._rl_input(outputs["pred_masks"]),
            outputs["object_decoder_image_sizes"],
        )
        batch_size, num_queries = policy_inputs[0].shape[:2]
        proposal_counts = torch.tensor(
            [len(target["labels"]) for target in targets],
            device=policy_inputs[0].device,
        )
        if (proposal_counts > num_queries).any():
            raise ValueError("GT instance count exceeds the number of mask proposals")
        # The GT supplies the proposal count only. Query bias selects which
        # predictions are eligible, without using GT identities or masks.
        proposal_rank = outputs["query_bias_logits"].detach().argsort(
            dim=-1, descending=True, stable=True
        )
        proposal_mask = torch.zeros(
            (batch_size, num_queries), dtype=torch.bool, device=policy_inputs[0].device
        )
        proposal_mask.scatter_(1, proposal_rank, (
            torch.arange(num_queries, device=proposal_counts.device)[None, :] <
            proposal_counts[:, None]
        ))
        k = self.object_rl_num_samples
        rollout_batch = 4
        sampled = []
        with torch.no_grad():
            for start in range(0, k, rollout_batch):
                repeats = min(rollout_batch, k - start)
                sampled_inputs = self._repeat_policy_inputs(policy_inputs, repeats)
                orders, _ = self.object_decoder.rollout_permutation(
                    *sampled_inputs, proposal_mask.repeat(repeats, 1), sample=True
                )
                sampled.extend(orders)
            greedy, _ = self.object_decoder.rollout_permutation(
                *policy_inputs, proposal_mask, sample=False
            )
            sampled_reward, greedy_reward = self._object_rollout_rewards(
                sampled, greedy, outputs, targets
            )
        # Sampling needs no graph. A full causal pass scores each fixed order,
        # avoiding a growing-prefix autograd graph for every sampled action.
        log_probabilities = []
        for start in range(0, k, rollout_batch):
            repeats = min(rollout_batch, k - start)
            scored_inputs = self._repeat_policy_inputs(policy_inputs, repeats)
            scores = self.object_decoder.permutation_log_probability(
                *scored_inputs, proposal_mask.repeat(repeats, 1),
                sampled[start * batch_size:(start + repeats) * batch_size],
            )
            log_probabilities.append(scores.reshape(repeats, batch_size))
        log_probability = torch.cat(log_probabilities)
        rl_loss, advantage = self._rl_policy_loss(
            sampled_reward, greedy_reward, log_probability
        )
        # An all-empty batch still needs a graph-connected zero for RL-only runs.
        rl_loss = rl_loss + self.object_decoder.bos.sum() * 0.0
        record_rl_diagnostics(sampled_reward, greedy_reward, advantage,
                              log_probability, rl_loss, reward_mode=self.object_rl_reward)
        return {"loss_object_rl": rl_loss,
                **self.loss_sequence_judge(outputs, targets, sampled + greedy)}

    def _rl_policy_loss(self, sampled_reward, greedy_reward, log_probability):
        loss_fn = scst_loss if self.object_rl_baseline == "scst" else rloo_self_critical_loss
        return loss_fn(sampled_reward, greedy_reward, log_probability)

    def loss_object_best_of_n(self, outputs, targets):
        """Imitate the best sample's ordered trajectory or unordered mask set."""
        query_bias = outputs.get("query_bias_logits")
        query_bias = self._rl_input(query_bias) if query_bias is not None else None
        policy_inputs = (
            self._rl_input(outputs["mask_embeddings"]),
            [self._rl_input(feature) for feature in outputs["object_decoder_image_features"]],
            self._rl_input(outputs["pred_masks"]),
            outputs["object_decoder_image_sizes"],
        )
        batch_size = policy_inputs[0].shape[0]
        k = self.object_rl_num_samples
        rollout_batch = 4
        sampled_orders = []
        trajectories = []
        with torch.no_grad():
            for start in range(0, k, rollout_batch):
                repeats = min(rollout_batch, k - start)
                sampled_inputs = self._repeat_policy_inputs(policy_inputs, repeats)
                orders, _, actions = self.object_decoder.rollout(
                    *sampled_inputs, sample=True, max_steps=self.object_rl_max_steps,
                    return_actions=True,
                    query_bias_logits=query_bias.repeat(repeats, 1) if query_bias is not None else None,
                    **self._policy_class_kwargs(outputs, repeats=repeats),
                )
                sampled_orders.extend(orders)
                trajectories.extend(actions)
            greedy_orders, _, _ = self.object_decoder.rollout(
                *policy_inputs, sample=False, max_steps=self.object_rl_max_steps,
                return_actions=True,
                query_bias_logits=query_bias,
                **self._policy_class_kwargs(outputs),
            )
            sampled_reward, greedy_reward = self._object_rollout_rewards(
                sampled_orders, greedy_orders, outputs, targets
            )
            best_trajectories, best_reward, winners = select_best_of_n(
                sampled_reward, greedy_reward, trajectories
            )
        if self.object_rl_objective == "best_of_n_set":
            loss, mask_nll, eof_nll, token_count, mask_count = (
                self.object_decoder.set_imitation_loss(
                    *policy_inputs, [trajectory[:-1] for trajectory in best_trajectories]
                )
            )
            metric_group = "set_imitation"
        else:
            if winners.any():
                winning_trajectories = [
                    trajectory for trajectory, wins in zip(best_trajectories, winners.tolist())
                    if wins
                ]
                log_probability = self.object_decoder.autoregressive_log_probability(
                    policy_inputs[0][winners],
                    [feature[winners] for feature in policy_inputs[1]],
                    policy_inputs[2][winners], policy_inputs[3], winning_trajectories,
                    query_bias_logits=query_bias[winners] if query_bias is not None else None,
                    **self._policy_class_kwargs(outputs, selected=winners),
                )
                token_count = sum(map(len, winning_trajectories))
                loss = -log_probability.sum() / token_count
            else:
                token_count = 0
                loss = self.object_decoder.eof.sum() * 0.0
            metric_group = "best_of_n"
            mask_nll = eof_nll = mask_count = None
        record_best_of_n_diagnostics(
            sampled_reward, greedy_reward, best_reward, winners,
            greedy_orders, best_trajectories, loss, token_count,
            metric_group=metric_group, mask_nll=mask_nll, eof_nll=eof_nll,
            mask_count=mask_count, reward_mode=self.object_rl_reward,
        )
        return {"loss_object_rl": loss,
                **self.loss_sequence_judge(outputs, targets, sampled_orders + greedy_orders)}

    def loss_object_rl_eof(self, outputs, targets):
        """RLOO over free decoding, including the sampled EOF action."""
        query_bias = outputs.get("query_bias_logits")
        query_bias = self._rl_input(query_bias) if query_bias is not None else None
        policy_inputs = (
            self._rl_input(outputs["mask_embeddings"]),
            [self._rl_input(feature) for feature in outputs["object_decoder_image_features"]],
            self._rl_input(outputs["pred_masks"]),
            outputs["object_decoder_image_sizes"],
        )
        batch_size = policy_inputs[0].shape[0]
        k = self.object_rl_num_samples
        rollout_batch = 4
        sampled = []
        trajectories = []
        with torch.no_grad():
            for start in range(0, k, rollout_batch):
                repeats = min(rollout_batch, k - start)
                sampled_inputs = self._repeat_policy_inputs(policy_inputs, repeats)
                orders, _, actions = self.object_decoder.rollout(
                    *sampled_inputs, sample=True, max_steps=self.object_rl_max_steps,
                    return_actions=True,
                    query_bias_logits=query_bias.repeat(repeats, 1) if query_bias is not None else None,
                    **self._policy_class_kwargs(outputs, repeats=repeats),
                )
                sampled.extend(orders)
                trajectories.extend(actions)
            greedy, _, greedy_actions = self.object_decoder.rollout(
                *policy_inputs, sample=False, max_steps=self.object_rl_max_steps,
                return_actions=True,
                query_bias_logits=query_bias,
                **self._policy_class_kwargs(outputs),
            )
            sampled_reward, greedy_reward = self._object_rollout_rewards(
                sampled, greedy, outputs, targets
            )
        if getattr(self, "hybrid_preferential_decoder_matching", False):
            outputs["greedy_panoptic_orders"] = greedy
        if getattr(self, "hybrid_selected_panoptic_supervision", False):
            # Choose per image from the exact sampled rewards used by RL, with
            # greedy included. No second rollout or imitation objective.
            candidates = torch.cat((sampled_reward, greedy_reward[None]), 0)
            winners = candidates.argmax(0).tolist()
            outputs["selected_panoptic_orders"] = [
                (sampled[winner * batch_size + image] if winner < k else greedy[image])
                for image, winner in enumerate(winners)
            ]
        log_probabilities = []
        for start in range(0, k, rollout_batch):
            repeats = min(rollout_batch, k - start)
            scored_inputs = self._repeat_policy_inputs(policy_inputs, repeats)
            scores = self.object_decoder.autoregressive_log_probability(
                *scored_inputs,
                trajectories[start * batch_size:(start + repeats) * batch_size],
                query_bias_logits=query_bias.repeat(repeats, 1) if query_bias is not None else None,
                **self._policy_class_kwargs(outputs, repeats=repeats),
            )
            log_probabilities.append(scores.reshape(repeats, batch_size))
        log_probability = torch.cat(log_probabilities)
        rl_loss, advantage = self._rl_policy_loss(
            sampled_reward, greedy_reward, log_probability
        )
        rl_loss = rl_loss + self.object_decoder.bos.sum() * 0.0
        sampled_lengths = sampled_reward.new_tensor(
            [len(order) for order in sampled]
        ).reshape(k, batch_size)
        greedy_lengths = greedy_reward.new_tensor([len(order) for order in greedy])
        record_rl_diagnostics(sampled_reward, greedy_reward, advantage,
                              log_probability, rl_loss,
                              sampled_lengths=sampled_lengths,
                              greedy_lengths=greedy_lengths, reward_mode=self.object_rl_reward)
        return {"loss_object_rl": rl_loss,
                **self.loss_sequence_judge(outputs, targets, sampled + greedy)}

    def loss_masks(self, outputs, targets, indices, num_masks):
        """Compute the losses related to the masks: the focal loss and the dice loss.
        targets dicts must contain the key "masks" containing a tensor of dim [nb_target_boxes, h, w]
        """
        assert "pred_masks" in outputs

        src_idx = self._get_src_permutation_idx(indices)
        tgt_idx = self._get_tgt_permutation_idx(indices)
        src_masks = outputs["pred_masks"]
        src_masks = src_masks[src_idx]
        masks = [t["masks"] for t in targets]
        # TODO use valid to mask invalid areas due to padding in loss
        target_masks, valid = nested_tensor_from_tensor_list(masks).decompose()
        target_masks = target_masks.to(src_masks)
        target_masks = target_masks[tgt_idx]

        if src_masks.shape[0] == 0:
            zero = outputs["pred_masks"].sum() * 0.0
            return {"loss_mask": zero, "loss_dice": zero}

        if self.mask_loss_type == "block":
            logits = src_masks.flatten(1)
            positive_counts, block_area, target_h, target_w = compute_mask_block_counts(
                target_masks, src_masks.shape[-2:]
            )
            positive_counts = positive_counts.to(logits)

            # This is algebraically identical to dense BCE, while retaining one
            # logit and one positive-pixel count per prediction block.
            loss_mask = (
                block_area * F.softplus(logits) - logits * positive_counts
            ).sum(1) / (target_h * target_w)

            probabilities = logits.sigmoid()
            numerator = 2 * (probabilities * positive_counts).sum(1)
            denominator = (
                block_area * probabilities.sum(1) + positive_counts.sum(1)
            )
            loss_dice = 1 - (numerator + 1) / (denominator + 1)
            return {
                "loss_mask": loss_mask.sum() / num_masks,
                "loss_dice": loss_dice.sum() / num_masks,
            }

        # No need to upsample predictions as we are using normalized coordinates :)
        # N x 1 x H x W
        src_masks = src_masks[:, None]
        target_masks = target_masks[:, None]

        with torch.no_grad():
            # sample point_coords
            point_coords = get_uncertain_point_coords_with_randomness(
                src_masks,
                lambda logits: calculate_uncertainty(logits),
                self.num_points,
                self.oversample_ratio,
                self.importance_sample_ratio,
            )
            # get gt labels
            point_labels = point_sample(
                target_masks,
                point_coords,
                align_corners=False,
            ).squeeze(1)

        point_logits = point_sample(
            src_masks,
            point_coords,
            align_corners=False,
        ).squeeze(1)

        losses = {
            "loss_mask": sigmoid_ce_loss_jit(point_logits, point_labels, num_masks),
            "loss_dice": dice_loss_jit(point_logits, point_labels, num_masks),
        }

        del src_masks
        del target_masks
        return losses

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_masks):
        loss_map = {
            'labels': self.loss_labels,
            'iou': self.loss_iou,
            'masks': self.loss_masks,
            'query_bias': self.loss_query_bias,
        }
        assert loss in loss_map, f"do you really want to compute {loss} loss?"
        return loss_map[loss](outputs, targets, indices, num_masks)

    def _mask_targets(self, targets, num_queries=None):
        """Append mask-only unions using query slots left by original objects."""
        if not self.fused_thing_masks:
            return targets
        result = []
        for target in targets:
            labels, masks = target["labels"], target["masks"]
            fusion_budget = (max(0, num_queries - len(labels))
                             if num_queries is not None else len(self.thing_class_ids))
            fused_labels, fused_masks = [], []
            for category in self.thing_class_ids:
                if len(fused_labels) >= fusion_budget:
                    break
                members = labels == category
                if members.sum().item() > 1:
                    fused_labels.append(labels[members][:1])
                    fused_masks.append(masks[members].bool().any(0).to(masks.dtype)[None])
            result.append(dict(
                target,
                labels=torch.cat([labels] + fused_labels),
                masks=torch.cat([masks] + fused_masks),
                num_object_targets=len(labels),
            ))
        return result

    @staticmethod
    def _object_indices(indices, targets):
        return [(src[tgt < len(target["labels"])], tgt[tgt < len(target["labels"])])
                for (src, tgt), target in zip(indices, targets)]

    def loss_selected_panoptic(self, outputs, targets):
        """Match the best painted map, supervise only its visible segments."""
        rl_losses = self.loss_object_rl(outputs, targets)
        batch_size = len(targets)
        plans = []
        for image, (order, target) in enumerate(zip(outputs["selected_panoptic_orders"], targets)):
            paint_order, groups, hard_masks = selected_segments(
                outputs["pred_masks"][image], outputs["pred_logits"][image], order,
                self.thing_class_ids, target["masks"].shape[-2:],
                reverse=self.object_rl_paint_order == "reverse",
            )
            predictions = segment_predictions(outputs, image, paint_order, groups)
            if groups and len(target["labels"]):
                matching = dict(predictions, pred_masks=(hard_masks * 20 - 10)[None])
                indices = self.matcher(matching, [target])
            else:
                empty = torch.empty(0, dtype=torch.long, device=outputs["pred_masks"].device)
                indices = [(empty, empty)]
            plans.append((paint_order, groups, indices))
        count = outputs["pred_masks"].new_tensor([sum(len(p[2][0][0]) for p in plans)])
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(count)
        num_masks = (count / get_world_size()).clamp_min(1).item()
        losses = dict(rl_losses)
        for depth, layer in enumerate([outputs] + outputs.get("aux_outputs", [])):
            suffix = "" if depth == 0 else f"_{depth - 1}"
            for image, (order, groups, indices) in enumerate(plans):
                predictions = segment_predictions(layer, image, order, groups)
                for loss in self.losses:
                    values = self.get_loss(loss, predictions, [targets[image]], indices, num_masks)
                    for key, value in values.items():
                        # Mask losses already use the distributed matched count.
                        value = value if loss == "masks" else value / batch_size
                        key += suffix
                        losses[key] = losses.get(key, 0) + value
        return losses


    @torch.no_grad()
    def _decoder_preferential_pairs(self, outputs_without_aux, mask_targets, greedy_orders):
        """Return per-image (pref_src, pref_tgt) pairs for painted selected queries with IoU>0.5 & same class."""
        pref_pairs = []
        total_pref = 0
        total_gt = 0
        reverse = getattr(self, "object_rl_paint_order", "forward") == "reverse"
        for b, (raw_order, target) in enumerate(zip(greedy_orders, mask_targets)):
            pred_masks = outputs_without_aux["pred_masks"][b]
            pred_logits = outputs_without_aux["pred_logits"][b]
            _, hm, wm = pred_masks.shape
            tgt_labels = target["labels"]
            tgt_masks = target["masks"]
            num_gt = len(tgt_labels)
            total_gt += num_gt

            order = list(reversed(raw_order)) if reverse else list(raw_order)
            order = [q for i, q in enumerate(order) if q not in order[i + 1:]]

            pref_src = []
            pref_tgt = []
            if order and num_gt > 0:
                sel_bin = pred_masks[order] > 0
                ranks = torch.arange(1, len(order) + 1, device=pred_masks.device)
                rank, winner = (sel_bin * ranks[:, None, None]).max(0)
                painted = torch.stack([(rank > 0) & (winner == i) for i in range(len(order))], dim=0)
                tgt_bin = F.interpolate(
                    tgt_masks[:, None].float(), size=(hm, wm), mode="nearest"
                )[:, 0] > 0.5
                p_flat = painted.flatten(1).float()
                t_flat = tgt_bin.flatten(1).float()
                inter = p_flat @ t_flat.T
                union = p_flat.sum(1, keepdim=True) + t_flat.sum(1, keepdim=True).T - inter
                iou = inter / union.clamp_min(1.0)
                sel_cls = pred_logits[order].argmax(-1)
                valid = (sel_cls[:, None] == tgt_labels[None, :]) & (iou > 0.5)
                if valid.any():
                    valid_scores = iou.masked_fill(~valid, -1.0)
                    used_q = set()
                    used_t = set()
                    flat_order = torch.argsort(valid_scores.flatten(), descending=True)
                    for flat_idx in flat_order.tolist():
                        score = valid_scores.flatten()[flat_idx].item()
                        if score <= 0.5:
                            break
                        si = flat_idx // num_gt
                        ti = flat_idx % num_gt
                        if si in used_q or ti in used_t:
                            continue
                        used_q.add(si)
                        used_t.add(ti)
                        pref_src.append(order[si])
                        pref_tgt.append(ti)

            total_pref += len(pref_tgt)
            pref_pairs.append((pref_src, pref_tgt))

        try:
            from detectron2.utils.events import get_event_storage
            storage = get_event_storage()
            storage.put_scalar("match/pref_gt_count", total_pref / max(len(mask_targets), 1))
            storage.put_scalar("match/hung_gt_count", (total_gt - total_pref) / max(len(mask_targets), 1))
            storage.put_scalar("match/pref_gt_ratio", total_pref / max(total_gt, 1))
        except Exception:
            pass
        return pref_pairs

    @torch.no_grad()
    def _merge_preferential_with_hungarian(self, layer_outputs, mask_targets, pref_pairs):
        """Lock pref_pairs and run Hungarian matching on remaining queries and GTs for any decoder layer."""
        indices = []
        for b, ((pref_src, pref_tgt), target) in enumerate(zip(pref_pairs, mask_targets)):
            pred_masks = layer_outputs["pred_masks"][b]
            pred_logits = layer_outputs["pred_logits"][b]
            num_queries = pred_masks.shape[0]
            tgt_labels = target["labels"]
            tgt_masks = target["masks"]
            num_gt = len(tgt_labels)

            used_q_set = set(pref_src)
            used_t_set = set(pref_tgt)
            rem_q = [q for q in range(num_queries) if q not in used_q_set]
            rem_t = [t for t in range(num_gt) if t not in used_t_set]

            src_list = list(pref_src)
            tgt_list = list(pref_tgt)
            if rem_q and rem_t:
                rem_q_t = torch.as_tensor(rem_q, dtype=torch.long, device=pred_masks.device)
                rem_t_t = torch.as_tensor(rem_t, dtype=torch.long, device=tgt_labels.device)
                sub_out = {
                    "pred_masks": pred_masks[rem_q_t][None],
                    "pred_logits": pred_logits[rem_q_t][None],
                }
                sub_tgt = [{"labels": tgt_labels[rem_t_t], "masks": tgt_masks[rem_t_t]}]
                h_src, h_tgt = self.matcher(sub_out, sub_tgt)[0]
                src_list.extend(rem_q_t[h_src].tolist())
                tgt_list.extend(rem_t_t[h_tgt].tolist())

            indices.append((
                torch.as_tensor(src_list, dtype=torch.int64),
                torch.as_tensor(tgt_list, dtype=torch.int64),
            ))
        return indices

    @torch.no_grad()
    def _preferential_decoder_matching(self, outputs_without_aux, mask_targets, greedy_orders):
        """Preferentially match object-decoder-selected queries (IoU>0.5 & same class), Hungarian for the rest."""
        pref_pairs = self._decoder_preferential_pairs(outputs_without_aux, mask_targets, greedy_orders)
        return self._merge_preferential_with_hungarian(outputs_without_aux, mask_targets, pref_pairs)

    def forward(self, outputs, targets):
        """This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        if getattr(self, "hybrid_selected_panoptic_supervision", False):
            return self.loss_selected_panoptic(outputs, targets)
        if getattr(self, "proposals_per_gt", 1) > 1:
            from .multiple_proposals import multiple_proposal_loss
            return multiple_proposal_loss(self, outputs, targets)

        outputs_without_aux = {k: v for k, v in outputs.items() if k != "aux_outputs"}
        mask_targets = self._mask_targets(targets, num_queries=outputs["pred_masks"].shape[1])
        if self.fused_thing_masks and any(
            len(target["labels"]) > outputs["pred_masks"].shape[1]
            for target in mask_targets
        ):
            raise ValueError(
                "Original instance targets exceed NUM_OBJECT_QUERIES; "
                "increase it to supervise every target."
            )

        # Retrieve the matching between the outputs of the last layer and the targets
        pref_rl_losses = None
        pref_pairs = None
        if (
            getattr(self, "hybrid_preferential_decoder_matching", False)
            and self.object_decoder is not None
            and self.object_rl_weight > 0
        ):
            pref_rl_losses = self.loss_object_rl(outputs, targets)
            pref_pairs = self._decoder_preferential_pairs(
                outputs_without_aux, mask_targets, outputs["greedy_panoptic_orders"]
            )
            indices = self._merge_preferential_with_hungarian(
                outputs_without_aux, mask_targets, pref_pairs
            )
        else:
            indices = self.matcher(outputs_without_aux, mask_targets)
        object_indices = self._object_indices(indices, targets)

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_masks = sum(len(t["labels"]) for t in mask_targets)
        num_masks = torch.as_tensor(
            [num_masks], dtype=torch.float, device=next(iter(outputs.values())).device
        )
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_masks)
        num_masks = torch.clamp(num_masks / get_world_size(), min=1).item()

        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            loss_targets, loss_indices = ((mask_targets, indices) if loss == "masks"
                                          else (targets, object_indices))
            losses.update(self.get_loss(loss, outputs, loss_targets, loss_indices, num_masks))
        if self.object_decoder is not None:
            if self.object_rl_weight <= 0:
                losses.update(self.loss_object_decoder(outputs, object_indices, targets))
            if self.object_rl_weight > 0:
                losses.update(
                    pref_rl_losses if pref_rl_losses is not None else self.loss_object_rl(outputs, targets)
                )

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if "aux_outputs" in outputs:
            for i, aux_outputs in enumerate(outputs["aux_outputs"]):
                if pref_pairs is not None:
                    indices = self._merge_preferential_with_hungarian(
                        aux_outputs, mask_targets, pref_pairs
                    )
                else:
                    indices = self.matcher(aux_outputs, mask_targets)
                object_indices = self._object_indices(indices, targets)
                for loss in self.losses:
                    loss_targets, loss_indices = ((mask_targets, indices) if loss == "masks"
                                                  else (targets, object_indices))
                    l_dict = self.get_loss(loss, aux_outputs, loss_targets, loss_indices, num_masks)
                    l_dict = {k + f"_{i}": v for k, v in l_dict.items()}
                    losses.update(l_dict)

        return losses

    def __repr__(self):
        head = "Criterion " + self.__class__.__name__
        body = [
            "matcher: {}".format(self.matcher.__repr__(_repr_indent=8)),
            "losses: {}".format(self.losses),
            "weight_dict: {}".format(self.weight_dict),
            "num_classes: {}".format(self.num_classes),
            "eos_coef: {}".format(self.eos_coef),
            "num_points: {}".format(self.num_points),
            "oversample_ratio: {}".format(self.oversample_ratio),
            "importance_sample_ratio: {}".format(self.importance_sample_ratio),
            "mask_loss_type: {}".format(self.mask_loss_type),
            "fused_thing_masks: {}".format(self.fused_thing_masks),
        ]
        _repr_indent = 4
        lines = [head] + [" " * _repr_indent + line for line in body]
        return "\n".join(lines)
