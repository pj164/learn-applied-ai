# Module 3 — Concept Notes: Tensors

> Code: `module_3_tensors.py` · Run: `uv run python module_3_tensors.py`

---

## What a tensor is

A **tensor** is an n-dimensional array of numbers. That is the entire
definition. The word comes from physics, where it means something considerably
fancier; in deep learning it just means "array".

| ndim | Name | Example in this project |
|---|---|---|
| 0 | scalar | the loss value; `y_train[0]` |
| 1 | vector | one transaction's bag-of-words, shape `(588,)` |
| 2 | matrix | the whole training set, shape `(620, 588)` |
| 3 | — | a batch of token sequences, `(batch, seq_len, embed_dim)` |
| 4 | — | a batch of images, `(batch, channels, height, width)` |

What makes it a *PyTorch* tensor rather than a NumPy array is three things
bolted on: it can live on a GPU, it can record the operations performed on it
so gradients can be computed backwards (Module 4), and it plugs into
`nn.Module`.

## The three properties that cause every bug

### Shape

Read a shape left to right as "how many along each dimension". For 2-D data
the convention is **(batch, features)**: dimension 0 counts *examples*,
dimension 1 counts *numbers per example*.

The single most important habit in PyTorch: **when something breaks, print
`.shape` of every operand before you change a line of code.** Most errors are
a shape you assumed rather than checked.

Indexing and slicing differ in a way that bites constantly:

```python
X[0]      # shape (588,)   -- indexing REMOVES dimension 0
X[0:1]    # shape (1, 588) -- slicing KEEPS it
```

A model expects a batch. Passing `X[0]` where `X[0:1]` was needed is the
canonical first-day error, and `unsqueeze(0)` is the canonical fix.

### Dtype

| dtype | Used for | Why |
|---|---|---|
| `float32` | features, weights, activations, gradients | The universal default. Half the memory of float64, ~30× faster on GPUs, and the extra precision buys nothing when gradients are noisy estimates anyway. |
| `int64` (`long`) | class labels | These are *indices*, not measurements. `CrossEntropyLoss` requires int64 and will refuse anything else. |
| `bool` | masks | The output of `X != 0`, `preds == labels`. |

PyTorch deliberately **refuses to auto-promote** across dtypes in matmul. The
script triggers `expected m1 and m2 to have the same dtype, but got: float !=
double` on purpose. This strictness is a feature: silent promotion in a
training loop can double your memory use and halve your speed without any
visible symptom.

The most-Googled error in all of PyTorch is `expected target dtype to be Long
or Byte, but got Float` — labels created as floats. Section 9(c) triggers it
so you recognise it on sight.

### Device

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

Every tensor lives in exactly one place, and operations require all operands
to be in the *same* place. `Expected all tensors to be on the same device` is
the third of the big three errors.

For this project CPU is genuinely the right choice, and not as a concession:
with 620×588 inputs, the cost of shipping data across the PCIe bus to a GPU
exceeds the cost of the arithmetic. GPUs win on *large* tensors, where the
transfer is amortised across enormous amounts of parallel work. Knowing when
*not* to reach for a GPU is part of knowing how to use one.

## Broadcasting

When shapes do not match, PyTorch tries to align them by a fixed rule:
compare dimensions **from the right**, and for each pair, they are compatible
if they are equal or one of them is 1. Missing leading dimensions count as 1.

```
  (4, 588)
+    (588,)     →  aligns as (1, 588) → (4, 588)   ✓
```

The size-1 dimension is *virtually* repeated — no memory is copied. This is
what lets a bias vector of shape `(10,)` be added to a score matrix of shape
`(620, 10)`, which is exactly what `nn.Linear` does internally.

Broadcasting is powerful and dangerous in the same way. It will happily
produce a `(620, 620)` tensor from an operation you meant to give `(620,)`,
and the code will run. If a tensor is suddenly much bigger than you expected,
suspect an accidental broadcast.

## The one operation everything is built from

```python
scores = X @ W + b
```

That is a linear layer. The whole of Module 4 and most of Module 5 is this
line plus machinery for choosing good values of `W` and `b`.

The shape arithmetic is the trick:

```
(620, 588) @ (588, 10)  →  (620, 10)
      ^^^^^^^^^^^                     inner dimensions must match, and cancel
 ^^^^^          ^^^                   outer dimensions survive
```

Semantically: `W` has one column per category and one row per vocabulary
token. Entry `W[i, c]` is "how much does seeing token *i* argue for category
*c*". The matrix multiply computes, for every transaction and every category,
the sum over tokens of (count of token) × (that token's weight for that
category). One number per (transaction, category) pair — 6,200 numbers.

Then `argmax(dim=1)` collapses the 10 scores of each row into the index of the
largest, giving one predicted class per transaction.

**Note what the script measured: random untrained weights got ~10% accuracy,
essentially the 10% you would get by guessing.** The plumbing is correct; the
weights are worthless. Establishing that separation — "shapes flow correctly"
is a different claim from "the model works" — is the point of this module.

## Reductions and `dim`

`dim=k` means **collapse dimension k**; the result has that dimension removed.

```
(620, 588) --sum(dim=1)--> (620,)    one number per transaction
(620, 588) --sum(dim=0)--> (588,)    one number per vocabulary token
```

Getting this backwards is the most dangerous class of PyTorch bug, because
nothing raises. The code runs, the shapes are plausible, and the numbers are
meaningless. Say the meaning out loud before you write the `dim`: "I want one
answer *per transaction*, so I am collapsing the *feature* dimension, which is
dimension 1."

## The NumPy bridge (and a trap)

scikit-learn and matplotlib speak NumPy, so Modules 6 and 7 need conversions.
The full defensive idiom is:

```python
array = tensor.detach().cpu().numpy()
```

- `.detach()` — drop the autograd history (Module 4), otherwise PyTorch raises
  on any tensor that requires gradients.
- `.cpu()` — move off the GPU, since NumPy cannot read GPU memory.
- `.numpy()` — the conversion itself.

**The trap:** `.numpy()` *shares* memory with the tensor when both are on the
CPU. The script proves it — writing to the tensor changes the NumPy array. Use
`.clone()` if you need an independent copy.

---

## PyTorch vs. NumPy: the same tradeoff as Module 2

Everything in this module could be done in NumPy, with nearly identical
syntax. What does PyTorch add?

| | NumPy | PyTorch |
|---|---|---|
| n-d arrays, broadcasting, matmul | ✓ | ✓ (deliberately near-identical API) |
| GPU / Apple-Silicon execution | ✗ | ✓ via `.to(device)` |
| **Automatic differentiation** | ✗ | ✓ — the reason it exists (Module 4) |
| Neural network layers, optimisers | ✗ | ✓ `torch.nn`, `torch.optim` |
| Mature scientific ecosystem | ✓ (scipy, sklearn, pandas) | partial |

The API similarity is intentional: PyTorch wants NumPy users to feel at home.
And the same reasoning as Module 2 applies — you *could* implement gradients
yourself over NumPy arrays (Karpathy's micrograd, linked below, does exactly
that in ~100 lines, and it is worth reading once). You would then spend the
rest of your career using an autograd library, because correctness and speed
matter more than the fiftieth reimplementation.

---

## Check your understanding

1. `X_train[0]` and `X_train[0:1]` contain identical numbers. Why does passing
   the first one to a model usually fail?
2. Why are features `float32` but labels `int64`? Give a reason for each that
   is not "because PyTorch says so".
3. `(620, 588) @ (588, 10)` gives `(620, 10)`. What does a single entry
   `scores[3, 7]` mean, in words about transactions and categories?
4. You want the average number of tokens per transaction. Is that
   `X.mean(dim=0)`, `X.mean(dim=1)`, or neither? What shape comes back?
5. Why does the script get ~10% accuracy, and what would it mean if random
   weights got 60%?

---

## For Additional Learning

**PyTorch fundamentals**

- PyTorch official tutorial, *Tensors* —
  <https://pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html>
- PyTorch, *Deep Learning with PyTorch: A 60 Minute Blitz* —
  <https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html>
- PyTorch docs, *torch.Tensor* — <https://pytorch.org/docs/stable/tensors.html>
  and *Tensor Attributes* (dtype/device/layout) —
  <https://pytorch.org/docs/stable/tensor_attributes.html>
- PyTorch docs, *Broadcasting semantics* —
  <https://pytorch.org/docs/stable/notes/broadcasting.html>. Short, and worth
  reading in full exactly once.
- Eli Stevens, Luca Antiga, Thomas Viehmann, *Deep Learning with PyTorch*
  (Manning) — Chapters 3–4 are the best book-length treatment of tensors.
  Free PDF: <https://pytorch.org/assets/deep-learning/Deep-Learning-with-PyTorch.pdf>

**Shapes, the recurring source of pain**

- Alexander Rush, *Tensor Considered Harmful* —
  <https://nlp.seas.harvard.edu/NamedTensor>. An argument that named
  dimensions would prevent most of the bugs in Section 8 of the script.
- PyTorch docs, *einsum* —
  <https://pytorch.org/docs/stable/generated/torch.einsum.html>, and Tim
  Rocktäschel's *Einsum is All You Need* —
  <https://rockt.ai/2018/04/30/einsum>. A notation that makes shape
  arithmetic explicit instead of implicit.

**NumPy background, if matmul intuition is shaky**

- NumPy, *the absolute basics for beginners* —
  <https://numpy.org/doc/stable/user/absolute_beginners.html>
- 3Blue1Brown, *Essence of Linear Algebra*, especially Chapter 4 "Matrix
  multiplication as composition" —
  <https://www.3blue1brown.com/topics/linear-algebra>

**GPUs and when they help**

- PyTorch, *CUDA semantics* —
  <https://pytorch.org/docs/stable/notes/cuda.html>
- Horace He, *Making Deep Learning Go Brrrr From First Principles* —
  <https://horace.io/brrr_intro.html>. Why small models are memory-bandwidth
  bound and a GPU does not help them.
