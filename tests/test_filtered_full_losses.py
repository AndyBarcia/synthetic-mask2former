"""Filtered full-resolution loss parity and removal of rejected mask gradients."""
import unittest
from unittest.mock import patch
import torch
from detectron2.utils.events import EventStorage
from mask2former.modeling.criterion import SetCriterion
from mask2former.modeling.matcher import HungarianMatcher
from mask2former.modeling.full_mask_losses import prepare_full_targets,dense_matched_losses
from mask2former.modeling.assigned_full_mask_losses import assigned_full_losses

@unittest.skipUnless(torch.cuda.is_available(),'CUDA loss checks')
class FilteredFullLossTests(unittest.TestCase):
 def test_values_and_gradients_match_dense_at_4x_and_8x(self):
  for scale in [4,8]:
   torch.manual_seed(42);x=torch.randn(1,4,2,3,device='cuda',requires_grad=True);y=x.detach().clone().requires_grad_()
   targets=[dict(labels=torch.tensor([1,2],device='cuda'),masks=torch.rand(2,2*scale,3*scale,device='cuda')>.5)]
   indices=[(torch.tensor([0,2,3],device='cuda'),torch.tensor([1,1,0],device='cuda'))]
   data=prepare_full_targets(dict(pred_masks=x),targets);bce,dice=assigned_full_losses(dict(pred_masks=x),data,indices)
   ref=dense_matched_losses(y[0,indices[0][0]],targets[0]['masks'][indices[0][1]],1.)
   torch.testing.assert_close(bce,ref['loss_mask'],atol=1e-5,rtol=1e-4);torch.testing.assert_close(dice,ref['loss_dice'],atol=1e-5,rtol=1e-4)
   (3*bce+5*dice).backward();(3*ref['loss_mask']+5*ref['loss_dice']).backward();torch.testing.assert_close(x.grad,y.grad,atol=1e-5,rtol=1e-4)
 def test_rejected_queries_have_no_mask_gradient_and_learn_no_object(self):
  matcher=HungarianMatcher(cost_class=2,cost_mask=5,cost_dice=5,cost_query_bias=0,num_points=0,mask_loss_type='full_cuda');matcher.standard_classification=True
  c=SetCriterion(2,matcher,{},.1,['labels','masks'],0,3.,.75,mask_loss_type='full_cuda',fused_thing_masks=False)
  c.standard_classification=True;c.proposals_per_gt=3;c.extra_proposal_min_iou=.5;c.extra_proposal_require_correct_class=True;c.extra_proposal_iou_thresholds=(.5,.9)
  masks=torch.tensor([[[[2.,2.],[2.,2.]],[[2.,-2.],[2.,-2.]],[[-2.,-2.],[-2.,-2.]]]],device='cuda',requires_grad=True)
  logits=torch.tensor([[[0.,5.,0.]]*3],device='cuda',requires_grad=True)
  outputs=dict(pred_masks=masks,pred_logits=logits);targets=[dict(labels=torch.tensor([1],device='cuda'),masks=torch.ones(1,8,8,dtype=torch.bool,device='cuda'))]
  captured=[]
  def teacher(out,indices,original):
   captured.append(indices);return {'loss_object_decoder':out['pred_logits'].sum()*0}
  with EventStorage(),patch.object(c,'loss_object_decoder',side_effect=teacher):losses=c(outputs,targets)
  self.assertEqual(captured[0][0][0].tolist(),[0]);sum(losses.values()).backward()
  self.assertGreater(float(masks.grad[0,0].abs().sum()),0.)
  self.assertEqual(float(masks.grad[0,1:].abs().sum()),0.)
  self.assertLess(float(logits.grad[0,1,2]),0.);self.assertLess(float(logits.grad[0,2,2]),0.)

if __name__=='__main__':unittest.main()
