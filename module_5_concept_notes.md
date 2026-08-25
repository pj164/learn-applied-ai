# Module 5 — Concept Notes: The Training Loop

> Code: `module_5_training_loop.py` · Run: `uv run python module_5_training_loop.py`

---

## The five lines

Strip away the logging, the batching, and the metrics, and every PyTorch
training script that has ever been written contains this:

```python
optimizer.zero_grad()               # 1. discard the previous step's gradients
logits = model(batch_X)             # 2. forward:  data → predictions
loss = criterion(logits, batch_y)   # 3. score:    predictions → one number
loss.backward()                     # 4. backward: fill every parameter's .grad
optimizer.step()                    # 5. update:   move every parameter downhill
```

Nothing in this module is conceptually new — Module 4 did all five by hand,
once. Module 5 puts them in a loop and lets them run 1,200 times.

Learn these five lines and their order. Reading somebody else's training
script becomes an exercise in spotting what they added *around* this core.

## `nn.Module`: what subclassing buys you

```python
class TransactionClassifier(nn.Module):
    def __init__(self, ...):
        super().__init__()                     # MUST come first
        self.hidden = nn.Linear(n_features, hidden_size)
        self.output = nn.Linear(hidden_size, n_classes)

    def forward(self, x):
        return self.output(F.relu(self.hidden(x)))
```

Three things happen for free:

1. **Parameter registration.** Assigning an `nn.Module` to `self` registers
   its parameters. `model.parameters()` then finds all 38,346 of them, which
   is how the optimiser knows what it is allowed to move. You never maintain
   a list by hand.
2. **Mode switching.** `.train()` / `.eval()` propagate to every child. It
   changes nothing in *our* model, but the moment you add `nn.Dropout` or
   `nn.BatchNorm`, forgetting `.eval()` at inference gives you randomly
   different predictions on every call. Build the habit now.
3. **Serialisation.** `.state_dict()` returns a plain dict of tensors.

**Call `model(x)`, never `model.forward(x)`.** The former goes through
`__call__`, which runs registered hooks and then `forward`. Calling `forward`
directly silently skips PyTorch's machinery.

## Why the ReLU is not decoration

Section 3 of the script proves this numerically. Two stacked linear layers
with nothing between them:

$$W_2(W_1 x + b_1) + b_2 = (W_2 W_1)x + (W_2 b_1 + b_2)$$

which is a *single* linear layer with weights $W_2W_1$ and bias
$W_2b_1 + b_2$. The script computes both and shows they are identical to
floating-point precision.

**Depth without non-linearity buys you exactly nothing.** No matter how many
linear layers you stack, the composition is one linear function.

`ReLU(x) = max(0, x)` breaks that collapse. It is the cheapest possible
non-linearity — a comparison and a select, no exponentials — and it is why
"deep" learning is deep. With it, the second layer can express functions the
first cannot, and the universal approximation theorem starts to apply.

## The three objects

Every training script has exactly these:

| Object | Holds | Our choice |
|---|---|---|
| **model** | the learnable parameters | `TransactionClassifier` |
| **criterion** (loss) | how wrong we are, as one scalar | `nn.CrossEntropyLoss` |
| **optimizer** | the update rule | `torch.optim.Adam` |

### Cross-entropy

For a single example with true class $y$ and predicted probabilities $p$:

$$L = -\log p_y$$

Only the probability assigned to the *correct* class matters. Assign it 0.9
and the loss is 0.105; assign it 0.1 and the loss is 2.303; assign it 0.01 and
the loss is 4.6. The logarithm punishes confident wrongness disproportionately,
which is exactly the incentive you want.

`nn.CrossEntropyLoss` fuses log-softmax with negative log-likelihood in one
numerically stable operation. It takes **raw logits**. Do not put a softmax at
the end of your model — Module 4's notes explain why at length.

### Why Adam rather than SGD

Plain SGD applies the same learning rate to every parameter:

$$p \leftarrow p - \eta \cdot g$$

Adam keeps a running average of each parameter's gradient (momentum) and of
its squared gradient (scale), and divides by the square root of the second:

$$p \leftarrow p - \eta \cdot \frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon}$$

The effect is a **per-parameter adaptive step size**. That matters
enormously for sparse bag-of-words features. The weight for `aws` gets a
gradient in nearly every batch; the weight for `zomato` gets one every twenty
batches. Under SGD the rare token's weight barely moves. Adam normalises by
the historical gradient magnitude, so the rare token takes proportionally
larger steps when it does appear.

Adam is the sensible default for almost everything. `lr=1e-3` is its
famous default and is usually a reasonable starting point.

### Weight decay

`weight_decay=1e-4` adds a penalty proportional to the squared magnitude of
the weights, pulling every weight toward zero unless the data actively pushes
back. It is a **regulariser**: it makes the model prefer simple explanations,
which is a defence against memorising the training set.

## Batching, epochs, and what a "step" is

- **Step (iteration):** one forward + backward + update, on one batch.
- **Epoch:** one complete pass over the training set.
- Here: 620 rows ÷ batch size 32 = 20 steps per epoch, × 60 epochs = **1,200
  parameter updates**.

Why batch at all?

| Batch size | Gradient quality | Updates per epoch | In practice |
|---|---|---|---|
| 1 (SGD) | very noisy | 620 | Slow, no hardware parallelism |
| 32 (mini-batch) | reasonable estimate | 20 | The sweet spot |
| 620 (full batch) | exact | 1 | Few updates, and it does not fit in memory at scale |

The gradient computed on a batch is a *noisy estimate* of the true gradient
over the whole dataset. That noise is not purely a cost — it helps the
optimiser escape sharp, poor minima. And batching is what lets the hardware
do useful parallel work: a matmul on 32 rows costs barely more wall-clock than
one on a single row.

**Reshuffling every epoch** matters. Without it, the sequence of gradient
steps repeats exactly each epoch and the model can latch onto data ordering.

## Reading the curves: this model overfits, on purpose

The run produces roughly:

```
epoch    train loss   val loss   val acc
    1        2.2939     2.2816     26.2%
   10        0.6984     0.9379     92.3%   ← best validation accuracy
   43           ~0.06     0.3673            ← lowest validation loss
   60        0.0392     0.3861     88.5%
```

Three things to read here.

**1. The `ln(C)` check passed.** Epoch 1 averaged 2.294 and $\ln(10) = 2.303$.
The model started out appropriately clueless, which means labels and
initialisation are sane.

**2. Training loss keeps falling; validation loss bottoms out and rises.**
That divergence *is* overfitting. After epoch ~43 the model is no longer
learning generalisable patterns — it is memorising individual training rows,
including the random reference numbers that carry no signal. With 620 training
rows and 38,346 parameters, it has more than enough capacity to do so.

The standard response is **early stopping**: keep the weights from the epoch
with the lowest validation loss rather than the last epoch. This is precisely
what the validation split exists for, and it is why Module 1 insisted on three
splits.

**3. Peak validation accuracy (92.3%) sits close to the data's ceiling.**
Module 1 computes that roughly 88% is the best any model can do, because 25%
of rows use a genuinely ambiguous vendor whose correct category is not
recoverable from the text. So the right question is never "is 90% good?" — it
is **"how close is 90% to the best achievable?"** Module 6 answers that
properly.

Note also that validation *accuracy* peaks (epoch 10) long before validation
*loss* bottoms out (epoch 43). They are different metrics and they disagree:
loss cares how confident the model is, accuracy only cares whether the argmax
is right. A model can become better calibrated while getting no more answers
correct, and vice versa.

## Saving: `state_dict`, not the object

```python
torch.save(model.state_dict(), "model.pt")            # save
model = TransactionClassifier(...)                    # rebuild architecture
model.load_state_dict(torch.load(path, weights_only=True))   # then load
```

Saving the model *object* pickles your class definition and module layout into
the file, so it breaks when you rename a file or refactor a class. The state
dict is just a dict of tensors — plain data.

Note `weights_only=True`. `torch.load` historically used pickle, which can
execute arbitrary code from a malicious checkpoint. `weights_only=True`
restricts loading to tensors and is now the default in PyTorch 2.6+. Use it
for anything you did not create yourself.

And note the ordering: you must **construct the model first**, then pour the
weights in. A state dict has no idea what architecture it came from.

---

## Looking ahead: what Hugging Face's `Trainer` would abstract away

A later project will redo this exact task with a transformer and Hugging
Face's `Trainer` API. It is worth knowing now what that swap actually changes,
because from the outside it looks like the training loop disappears.

It does not disappear. It gets hidden. Roughly this much code:

```python
from transformers import Trainer, TrainingArguments

trainer = Trainer(
    model=model,
    args=TrainingArguments(output_dir="out", num_train_epochs=60,
                           per_device_train_batch_size=32,
                           learning_rate=1e-3, eval_strategy="epoch"),
    train_dataset=train_ds,
    eval_dataset=val_ds,
    compute_metrics=accuracy_fn,
)
trainer.train()
```

`trainer.train()` runs the same five lines. What the abstraction handles for
you, none of which is conceptually new but all of which is fiddly:

- The epoch/batch loops, `zero_grad`/`backward`/`step` ordering, and gradient
  accumulation for simulating large batches.
- Optimiser and **learning-rate scheduler** construction, including the
  linear-warmup-then-decay schedule that transformers essentially require.
- Moving batches to the right device; mixed-precision (fp16/bf16) training;
  gradient clipping.
- Periodic evaluation, metric logging, and integration with TensorBoard /
  Weights & Biases.
- Checkpointing every N steps, resuming from a crash, and
  `load_best_model_at_end` — which is the early stopping we discussed above,
  as a config flag.
- Multi-GPU and distributed training, which is a genuinely hard problem you do
  not want to solve yourself.

The tradeoff is the same one as Module 2's vectorisers and Module 5's
`DataLoader`, and it is the recurring theme of this whole course: the library
version is more robust, more featureful, and less yours. When `Trainer` does
something surprising — and it will — the only way to debug it is to know what
those five lines are doing underneath. That is why we wrote them out first.

---

## Check your understanding

1. Why must `super().__init__()` be the first line of `__init__`?
2. Remove the `F.relu` from `forward()`. What is the model then equivalent to,
   and roughly what accuracy would you expect?
3. Training loss is 0.039 and validation loss is 0.386. Which number tells you
   more about how the model will behave on next month's transactions?
4. Validation accuracy peaked at epoch 10 but validation loss bottomed at
   epoch 43. Which epoch's weights would you ship, and why?
5. You change `BATCH_SIZE` from 32 to 620 and keep everything else fixed. How
   many parameter updates does training now perform, and what would you expect
   to happen to the final loss?
6. What exactly goes wrong if you delete `optimizer.zero_grad()`?

---

## For Additional Learning

**The training loop and PyTorch idiom**

- PyTorch, *Optimizing Model Parameters* —
  <https://pytorch.org/tutorials/beginner/basics/optimization_tutorial.html>
- Jeremy Howard, *What is torch.nn really?* —
  <https://pytorch.org/tutorials/beginner/nn_tutorial.html>. Builds a training
  loop from raw tensors and then refactors it into `nn.Module`, `Dataset`, and
  `DataLoader` one step at a time. The perfect companion to this module.
- PyTorch, *Saving and Loading Models* —
  <https://pytorch.org/tutorials/beginner/saving_loading_models.html>

**Optimisers**

- Diederik Kingma & Jimmy Ba, *Adam: A Method for Stochastic Optimization*
  (2014) — <https://arxiv.org/abs/1412.6980>
- Sebastian Ruder, *An overview of gradient descent optimization algorithms* —
  <https://www.ruder.io/optimizing-gradient-descent/> (also
  <https://arxiv.org/abs/1609.04747>). The best single tour of SGD → momentum
  → Adagrad → RMSProp → Adam.
- Gabriel Goh, *Why Momentum Really Works* (Distill, 2017) —
  <https://distill.pub/2017/momentum/>. Interactive and genuinely illuminating.
- Ilya Loshchilov & Frank Hutter, *Decoupled Weight Decay Regularization*
  (2017) — <https://arxiv.org/abs/1711.05101>, on why `AdamW` exists and
  Adam's `weight_decay` is subtly not what you think.

**Overfitting, regularisation and early stopping**

- Stanford CS231n, *Neural Networks Part 3: Learning and Evaluation* —
  <https://cs231n.github.io/neural-networks-3/>. Includes the classic
  annotated loss-curve diagnostics.
- Goodfellow, Bengio & Courville, *Deep Learning*, Chapter 7
  "Regularization for Deep Learning", §7.8 on early stopping —
  <https://www.deeplearningbook.org/contents/regularization.html>
- Andrej Karpathy, *A Recipe for Training Neural Networks* —
  <https://karpathy.github.io/2019/04/25/recipe/>. Especially "overfit a
  single batch first", the fastest sanity check in existence.

**Batch size and learning rate**

- Leslie Smith, *Cyclical Learning Rates for Training Neural Networks* —
  <https://arxiv.org/abs/1506.01186>, source of the LR-range-test idea.
- Priya Goyal et al., *Accurate, Large Minibatch SGD* —
  <https://arxiv.org/abs/1706.02677>, on how batch size and learning rate
  interact at scale.

**The Hugging Face `Trainer` preview**

- Hugging Face, *Trainer* API reference —
  <https://huggingface.co/docs/transformers/main_classes/trainer>
- Hugging Face NLP Course, Chapter 3, "Fine-tuning a pretrained model" —
  <https://huggingface.co/learn/nlp-course/chapter3/1>. Section 4 deliberately
  shows "a full training loop" written by hand next to the `Trainer` version,
  which is the same pedagogical move as this course.
