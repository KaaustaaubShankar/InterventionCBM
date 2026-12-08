# Joint CBM Training Protocol: Sigmoid Bottleneck

This document describes the end-to-end training protocol for Joint Concept Bottleneck Models (CBMs) with sigmoid activations at the concept bottleneck, as implemented in `ConceptBottleneck/CUB/`.

---

## Overview

A Joint CBM with sigmoid (`Joint0.01SigmoidModel`) trains the full pipeline X → C → Y end-to-end in a single pass, with sigmoid applied to concept logits before they are passed to the label predictor. This contrasts with the non-sigmoid joint model (raw logits passed through) and the sequential/independent models (two separate training stages).

The model is composed of two sub-models chained in `End2EndModel`:

- **Stage 1** (`model1`): A pretrained InceptionV3 backbone with 112 separate FC heads, each outputting a scalar concept logit. This is the X → C module.
- **Stage 2** (`model2`): A linear MLP (or optionally a two-layer MLP with ReLU) that takes the 112 sigmoid-transformed concept values and outputs class logits. This is the C → Y module.

---

## Architecture

### End2EndModel (`template_model.py`)

```python
class End2EndModel(torch.nn.Module):
    def forward_stage2(self, stage1_out):
        # With use_sigmoid=True:
        attr_outputs = [torch.nn.Sigmoid()(o) for o in stage1_out]
        stage2_inputs = torch.cat(attr_outputs, dim=1)  # shape: (N, 112)
        all_out = [self.sec_model(stage2_inputs)]        # class logits
        all_out.extend(stage1_out)                       # raw concept logits appended
        return all_out
```

Key points:
- Sigmoid is applied only at the bottleneck interface (C → Y input). The raw pre-sigmoid concept logits are still returned and used for the X → C loss.
- During training with `use_aux=True`, InceptionV3 returns both main and auxiliary outputs; `End2EndModel.forward` calls `forward_stage2` on both branches.
- The concept outputs from stage 1 are scalars (dim=1 each), so after sigmoid and concatenation the stage 2 input is a vector of 112 values in (0, 1).

### Stage 1: InceptionV3 bottleneck (`Inception3`)

The backbone is InceptionV3 modified with `bottleneck=True`. In this mode:
- No class prediction head is added.
- 112 separate `FC(2048, 1, expand_dim)` layers are attached to the 2048-dim pooled representation.
- An auxiliary head (`InceptionAux`) mirrors this structure at the mixed_6e feature map (768-dim), also with 112 FC outputs.

Weights are initialized via truncated normal (stddev=0.1). Batch norm layers are initialized to weight=1, bias=0.

### Stage 2: MLP (`MLP`)

```python
# n_class_attr=2 (binary attributes), so input_dim = 112
model2 = MLP(input_dim=112, num_classes=200, expand_dim=0)
# With expand_dim=0: single Linear(112, 200) layer
```

If `expand_dim > 0`, a two-layer MLP is used: `Linear(112, expand_dim) → ReLU → Linear(expand_dim, 200)`.

---

## Loss Function

The total loss combines a task prediction loss and a per-concept attribute loss:

```
L_total = L_task + lambda * sum_k(L_concept_k)
```

With `normalize_loss=True`:
```
L_total = (L_task + lambda * sum_k(L_concept_k)) / (1 + lambda * K)
```
where K = 112 (number of concepts) and lambda = `attr_loss_weight`.

### Task loss

`CrossEntropyLoss` on the class predictions (output index 0).

### Concept loss

`BCEWithLogitsLoss` per attribute, applied to the **raw** (pre-sigmoid) concept logits against binary attribute labels. With `weighted_loss=multiple`, each attribute gets its own per-class imbalance weight computed from the training data:

```python
attr_criterion[i] = BCEWithLogitsLoss(weight=torch.FloatTensor([imbalance_ratio_i]))
```

This means sigmoid is baked into the loss function (BCEWithLogitsLoss applies sigmoid internally), so gradients flow correctly through the raw logits.

### Auxiliary logits

When `use_aux=True` and the model is in training mode, InceptionV3 returns auxiliary outputs. Each loss term is computed as:

```
loss = 1.0 * criterion(main_output) + 0.4 * criterion(aux_output)
```

---

## Training Hyperparameters

The canonical Joint Sigmoid configuration from `experiments.sh` (lines 64–66):

| Parameter | Value |
|-----------|-------|
| `attr_loss_weight` (λ) | 0.01 |
| `lr` | 0.001 |
| `weight_decay` | 0.0004 |
| `batch_size` | 64 |
| `epochs` | 1000 |
| `optimizer` | SGD (momentum=0.9) |
| `scheduler_step` | 1000 |
| `pretrained` | True (ImageNet) |
| `use_aux` | True |
| `weighted_loss` | multiple |
| `normalize_loss` | True |
| `n_attributes` | 112 |
| `n_class_attr` | 2 (binary) |
| `expand_dim` | 0 |

Flags: `-end2end -use_sigmoid`

Example command:
```bash
python3 src/experiments.py cub Joint --seed 1 \
  -ckpt 1 \
  -log_dir Joint0.01SigmoidModel__Seed1/outputs/ \
  -e 1000 \
  -optimizer sgd \
  -pretrained \
  -use_aux \
  -use_attr \
  -weighted_loss multiple \
  -data_dir CUB_processed/class_attr_data_10 \
  -n_attributes 112 \
  -attr_loss_weight 0.01 \
  -normalize_loss \
  -b 64 \
  -weight_decay 0.0004 \
  -lr 0.001 \
  -scheduler_step 1000 \
  -end2end \
  -use_sigmoid
```

---

## Learning Rate Schedule

`torch.optim.lr_scheduler.StepLR` with:
- `step_size = scheduler_step` (1000 epochs)
- `gamma = 0.1` (multiply LR by 0.1 each step)

The schedule runs until `stop_epoch`, computed as:

```python
stop_epoch = int(math.log(MIN_LR / lr) / math.log(LR_DECAY_SIZE)) * scheduler_step
# With lr=0.001, MIN_LR=0.0001, LR_DECAY_SIZE=0.1:
# stop_epoch = int(log(0.1) / log(0.1)) * 1000 = 1000
```

No further LR updates occur after `stop_epoch`.

---

## Data

- **Dataset**: CUB-200-2011 (`CUB_processed/class_attr_data_10`)
- **Images**: 299×299, loaded for InceptionV3
- **Concepts**: 112 binary attributes (presence/absence of visual features)
- **Classes**: 200 bird species
- **Splits**: `train.pkl`, `val.pkl`, `test.pkl`
- **Retraining**: With `-ckpt 1`, the final model is retrained on train+val combined. Validation loss/accuracy during this phase uses the training set (no held-out eval).

Input normalization (when `transform_input=True`):
```python
x_ch0 = x[:, 0] * (0.229 / 0.5) + (0.485 - 0.5) / 0.5
x_ch1 = x[:, 1] * (0.224 / 0.5) + (0.456 - 0.5) / 0.5
x_ch2 = x[:, 2] * (0.225 / 0.5) + (0.406 - 0.5) / 0.5
```

---

## Early Stopping

Two conditions trigger early stopping during initial training (not retraining):

1. If `epoch >= 100` and `val_acc < 3%`: terminates to avoid wasted compute on degenerate runs.
2. If `epoch - best_val_epoch >= 100`: terminates when validation accuracy has not improved for 100 consecutive epochs.

Best model checkpointing: saves `best_model_{seed}.pth` whenever validation accuracy improves.

---

## Evaluation

### Standard inference

At test time, `End2EndModel.forward` (non-training mode) applies sigmoid to concept logits before passing to the MLP. No aux logits are used.

### Test-Time Intervention (TTI)

The sigmoid joint model supports TTI, where ground-truth concept values replace predicted ones at inference:

```bash
python3 src/CUB/tti.py \
  -model_dirs Joint0.01SigmoidModel__Seed{1,2,3}/outputs/best_model_{1,2,3}.pth \
  -use_sigmoid \
  -use_attr \
  -mode random \
  -n_trials 5 \
  -use_invisible \
  -class_level \
  -data_dir2 CUB \
  -data_dir CUB_processed/class_attr_data_10 \
  -log_dir TTI__Joint0.01SigmoidModel
```

The `-use_sigmoid` flag at TTI time ensures interventions are applied in the same sigmoid-transformed concept space used during training.

---

## Role of Sigmoid at the Bottleneck

Without sigmoid (`use_sigmoid=False`, `use_relu=False`), raw concept logits (unbounded real values) are concatenated and fed to the MLP. This can cause large-magnitude concept activations to dominate the label predictor.

With `use_sigmoid=True`, concept activations are squashed to (0, 1), making them:
1. Interpretable as probabilities of concept presence.
2. Bounded, which stabilizes training of the C → Y MLP.
3. Consistent with interventions: when a human intervenes and sets a concept to 0 or 1, the sigmoid-transformed concept space is the natural domain for this operation.

Note that the X → C loss still uses raw logits via `BCEWithLogitsLoss` — sigmoid is not double-applied. The gradient through the bottleneck to the backbone flows through both paths: the concept loss gradient (through raw logits) and the task loss gradient (through sigmoid → MLP → CrossEntropy).
