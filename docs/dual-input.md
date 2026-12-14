# Dual-input COCO training

The Prefix-LM object decoder receives the predicted quality and foreground
probability as separate, detached features after the mask geometry. The mask
embeddings retain their gradient path. The binary quality target is one when
any ground-truth mask of the predicted foreground class has IoU strictly above
0.5 at proposal resolution. Every query receives this supervision, including
duplicates. Standard one-to-one matching and no-object classification remain
enabled.

Use the existing Mask2Former training environment with COCO available under
`DETECTRON2_DATASETS`. Initialize the evaluator from the repository root and
make its Python package available on the training node.

```bash
git submodule update --init panoptic-evaluator
export PYTHONPATH="$PWD:$PWD/panoptic-evaluator${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest discover -s tests -p test_dual_input.py -v
```

The long configuration is
`configs/coco/panoptic-segmentation/maskformer2_R50_bs16_365k_dual_input.yaml`.
It starts from ImageNet R50, uses global batch 16 and eight RLOO samples,
and keeps the COCO Mask2Former learning-rate drops at 327778 and 355092.
The 365000 iteration limit is shorter than the stock 368750. The 100k
reference configuration keeps the original drops at 80000 and 95000.
Both configurations inherit the 512-pixel training setup.

For a two-GPU allocation, run from the repository root with the environment
activated. This example logs the exit status and resumes an existing run in
the same output directory. Use a fresh output directory for a new experiment.

```bash
mkdir -p output/coco_R50_bs16_365k_dual_input
tmux new-session -d -s dual365 'python -u train_net.py --resume --num-gpus 2 --dist-url auto --config-file configs/coco/panoptic-segmentation/maskformer2_R50_bs16_365k_dual_input.yaml >> output/coco_R50_bs16_365k_dual_input/train.log 2>&1; echo $? > output/coco_R50_bs16_365k_dual_input/exit_code'
tmux list-panes -t dual365
tail -f output/coco_R50_bs16_365k_dual_input/train.log
```

The dual decoder projects 263 features per query. Start with the configured
backbone weights or resume a dual-input checkpoint. A quality-only decoder
uses 262 features and has incompatible input projection weights.
