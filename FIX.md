# PANGAEA Segmentation Evaluator Fix

## Issue

A THOR segmentation run can fail during evaluation even though training and the UNet baseline complete successfully.

Two CUDA-related/confusion-matrix issues may occur in `pangaea/engine/evaluator.py`:

```text
NotImplementedError: "bincount_cuda" not implemented for 'Float'
```

or:

```text
RuntimeError: shape '[1, 1]' is invalid for input of size 552
```

The second error indicates that the evaluator believes it has a one-class confusion matrix, while `torch.bincount` produced 552 histogram entries. In this case, `bincount` flattened labels beyond the configured matrix shape.

## Root cause

The segmentation evaluator constructs a confusion matrix using:

```python
pred * self.num_classes + target
```

This requires:

- `pred` and `target` to be integer tensors
- one-dimensional tensors for `torch.bincount`
- `pred` and `target` to contain class indices between `0` and `num_classes - 1`
- `self.num_classes` to match the resolved dataset configuration

THOR can return predictions or targets with a dtype or label shape that differs from the UNet path. HLS Burn Scars is a two-class dataset, so the evaluator should derive a `2 x 2` confusion matrix.

The message `shape '[1, 1]' is invalid for input of size 552` is therefore not a matrix-reshaping solution problem. It is evidence that the evaluator's class count or label validity check was reached incorrectly.

## Code fix

Replace the confusion-matrix counting block with integer casting and explicit validation:

```python
pred = pred.to(torch.long).reshape(-1)
target = target.to(torch.long).reshape(-1)

if pred.numel() == 0:
    continue

if self.num_classes < 2:
    raise RuntimeError(
        f"SegEvaluator found only {self.num_classes} class(es) "
        f"({self.classes}); HLS/Burn-Scars segmentation requires 2. "
        "Check the resolved dataset configuration and ensure "
        "`dataset=thor_hlsburnscars` is active."
    )

pred_min, pred_max = pred.min().item(), pred.max().item()
target_min, target_max = target.min().item(), target.max().item()

if pred_min < 0 or pred_max >= self.num_classes:
    raise RuntimeError(
        f"Prediction labels are outside [0, {self.num_classes - 1}]: "
        f"range=[{pred_min}, {pred_max}]"
    )

if target_min < 0 or target_max >= self.num_classes:
    raise RuntimeError(
        f"Target labels are outside [0, {self.num_classes - 1}]: "
        f"range=[{target_min}, {target_max}]"
    )

count = torch.bincount(
    pred * self.num_classes + target,
    minlength=self.num_classes ** 2,
)
confusion_matrix += count.view(
    self.num_classes,
    self.num_classes,
)
```

## Required HLS Burn Scars configuration

For the HLS Burn Scars dataset, the resolved evaluator configuration should contain:

```yaml
num_classes: 2
classes:
  - Not burned
  - Burn scar
ignore_index: -1
```

Predictions and targets after masking ignored pixels must contain only:

```text
0 = Not burned
1 = Burn scar
```

The ignore label `-1` is removed before confusion-matrix counting:

```python
valid_mask = target != self.ignore_index
pred, target = pred[valid_mask], target[valid_mask]
```

## Why the UNet run can work

UNet evaluation happens to preserve integer-compatible prediction and target tensors. THOR and `seg_upernet` can leave the evaluation tensors in a different shape or dtype depending on the decoder output and the active dataset configuration.

Casting both tensors to `torch.long` fixes the CUDA `bincount` dtype requirement. The additional validation prevents an invalid label or wrong class count from reaching a reshape operation and producing a misleading matrix-shape error.

## Rerun command

```bash
HYDRA_FULL_ERROR=1 torchrun --standalone --nnodes=1 --nproc-per-node=1 \
  pangaea/run.py \
  --config-name=train \
  dataset=thor_hlsburnscars \
  encoder=thor_vit_tiny \
  decoder=seg_upernet \
  preprocessing=seg_resize \
  criterion=cross_entropy \
  task=segmentation \
  num_workers=2 \
  test_num_workers=2
```

If the range diagnostic still reports invalid values, check the resolved HLS dataset configuration and the THOR decoder logits. Do not change the confusion-matrix shape to `552` or `552 / num_classes`; the expected shape for this dataset is `2 x 2`.
