"""Regression tests for the COCO dual-input Prefix-LM runs."""
import unittest
from pathlib import Path

import torch

from mask2former.utils.training_phases import phase_config
from train_net import Trainer, add_deeplab_config, add_maskformer2_config, get_cfg


def config(steps):
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskformer2_config(cfg)
    root = Path(__file__).resolve().parents[1]
    path = root / "configs/coco/panoptic-segmentation" / f"maskformer2_R50_bs16_{steps}k_dual_input.yaml"
    cfg.merge_from_file(str(path))
    cfg.MODEL.DEVICE = "cpu"
    return phase_config(cfg, "hybrid")


class DualInputTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.criterion = Trainer.build_model(config(365)).criterion

    def test_schedule(self):
        for steps, milestones in [(100, (80000, 95000)), (365, (327778, 355092))]:
            cfg = config(steps)
            self.assertEqual(cfg.SOLVER.MAX_ITER, steps * 1000)
            self.assertEqual(tuple(cfg.SOLVER.STEPS), milestones)
            self.assertEqual(cfg.MODEL.MASK_FORMER.PROPOSALS_PER_GT, 1)
            self.assertEqual(cfg.MODEL.MASK_FORMER.OBJECT_RL_NUM_SAMPLES, 8)

    def test_all_query_targets(self):
        # Two valid duplicates, one at the strict cutoff, one wrong class, then an empty image.
        mask = torch.tensor([[1., 1.], [0., 0.]])
        masks = mask.repeat(2, 4, 1, 1)
        masks[0, 2, 0, 1] = 0
        logits = torch.zeros(2, 4, self.criterion.num_classes + 1)
        logits[0, 3, 1] = 1
        logits[..., -1] = 2
        scores = torch.zeros(2, 4, requires_grad=True)
        outputs = dict(pred_masks=masks.requires_grad_(), pred_logits=logits.requires_grad_(),
                       pred_ious=scores)
        targets = [dict(labels=torch.tensor([0]), masks=mask[None]),
                   dict(labels=torch.empty(0, dtype=torch.long))]
        expected = torch.tensor([[1., 1., 0., 0.], [0., 0., 0., 0.]])
        torch.testing.assert_close(self.criterion.quality_targets(outputs, targets), expected)
        loss = self.criterion.loss_iou(outputs, targets, None, None)["loss_iou"]
        loss.backward()
        torch.testing.assert_close(scores.grad, (0.5 - expected) / scores.numel())
        self.assertIsNone(masks.grad)
        self.assertIsNone(logits.grad)

    def test_decoder_features(self):
        decoder = self.criterion.object_decoder
        emb = torch.randn(2, 5, 256, requires_grad=True)
        masks = torch.randn(2, 5, 4, 4)
        scores = torch.randn(2, 5, requires_grad=True)
        logits = torch.randn(2, 5, 134, requires_grad=True)
        for training in (True, False):
            decoder.train(training)
            x, _, _ = decoder._build_query_features(
                emb, logits, masks, no_background_class=decoder.no_background_class,
                pred_ious=scores, append_foreground=decoder.append_foreground)
            self.assertEqual(x.shape[-1], 263)
            torch.testing.assert_close(x[..., -2], scores.sigmoid())
            torch.testing.assert_close(x[..., -1], 1 - logits.softmax(-1)[..., -1])
            grad = torch.autograd.grad(decoder.in_proj(x).sum(), (emb, scores, logits), allow_unused=True)
            self.assertGreater(grad[0].abs().sum().item(), 0)
            self.assertEqual(grad[1:], (None, None))
