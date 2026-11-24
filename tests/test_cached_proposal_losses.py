"""Unique-target matching and cached filtered losses preserve exact supervision."""
import unittest
import torch
from mask2former.modeling.full_mask_losses import (
    prepare_full_targets, full_cuda_matching_loss, dense_matched_losses)
from mask2former.modeling.assigned_full_mask_losses import (
    assigned_full_losses, repeated_full_matching)
from mask2former.modeling.multiple_proposals import repeat_object_targets, filter_extra_proposals
from mask2former.modeling.matcher import HungarianMatcher


@unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
class CachedProposalLossTests(unittest.TestCase):
    def test_repeated_matching_and_cached_gradients(self):
        for scale in [4, 8]:
            for counts in [[3, 1, 0], [0, 0], [5, 2]]:
                with self.subTest(scale=scale, counts=counts):
                    torch.manual_seed(123)
                    b, q = len(counts), 7
                    x = torch.randn(b, q, 3, 5, device='cuda', requires_grad=True)
                    y = x.detach().clone().requires_grad_()
                    outputs = dict(pred_masks=x, pred_logits=torch.randn(b, q, 4, device='cuda'))
                    targets = [dict(labels=torch.randint(3, (n,), device='cuda'),
                                    masks=torch.rand(n, 3*scale, 5*scale, device='cuda') > .6)
                               for n in counts]
                    matcher = HungarianMatcher(cost_class=2, cost_mask=5, cost_dice=5,
                                               cost_query_bias=0, num_points=0, mask_loss_type='full_cuda')
                    matcher.standard_classification = True
                    repeated = repeat_object_targets(targets, 3)
                    with torch.no_grad():
                        reference, _ = full_cuda_matching_loss(matcher, outputs, repeated)
                    metadata = prepare_full_targets(outputs, targets)
                    indices, costs = repeated_full_matching(matcher, outputs, targets, metadata, 3)
                    for actual, expected in zip(indices, reference):
                        torch.testing.assert_close(actual[0], expected[0])
                        # Repeated slots of the same GT are interchangeable.
                        torch.testing.assert_close(actual[1] // 3, expected[1] // 3)
                    indices = filter_extra_proposals(outputs, targets, indices, 3, .5, True, (.5, .9))
                    pairs = [(a, g // 3) for a, g in indices]
                    bce, dice = assigned_full_losses(outputs, metadata, pairs, costs)
                    rbce, rdice = y.sum()*0, y.sum()*0
                    for image, (a, g) in enumerate(pairs):
                        if len(a):
                            loss = dense_matched_losses(y[image, a], targets[image]['masks'][g], 1.)
                            rbce = rbce + loss['loss_mask']
                            rdice = rdice + loss['loss_dice']
                    torch.testing.assert_close(bce, rbce, atol=1e-5, rtol=1e-4)
                    torch.testing.assert_close(dice, rdice, atol=1e-5, rtol=1e-4)
                    (3*bce + 5*dice).backward()
                    (3*rbce + 5*rdice).backward()
                    torch.testing.assert_close(x.grad, y.grad, atol=1e-5, rtol=1e-4)
