# Module 4 — Concept Notes: Autograd and Backpropagation

> Code: `module_4_single_neuron_autograd.py` · Run: `uv run python module_4_single_neuron_autograd.py`

---

## The question backpropagation answers

We have a model with 5,890 numbers in it and a loss that says how wrong the
model currently is. We want the loss to be smaller. The only thing we are
allowed to change is those 5,890 numbers.

So: **for each parameter, if I nudge it slightly up, does the loss go up or
down, and by how much?**

That set of answers is the **gradient** — a vector with one entry per
parameter, `∂L/∂p`. Once you have it, the learning rule is one line:

$$p \leftarrow p - \eta \cdot \frac{\partial L}{\partial p}$$

Move each parameter a small distance $\eta$ (the learning rate) in the
direction that *decreases* the loss. That is gradient descent, and the script's
Section 7 does exactly this and watches the loss fall from 2.28 to 1.62.

Everything else in this module is about how to get the gradient.

## Autograd is the chain rule, bookkept

Section 1 does the whole thing on a single scalar neuron:

$$L = (wx + b - t)^2$$

Differentiate by hand with the chain rule, writing $e = wx + b - t$:

$$\frac{\partial L}{\partial w} = 2e \cdot x, \qquad \frac{\partial L}{\partial b} = 2e$$

With $w=2, b=-1, x=3, t=4$: $e = 1$, so $\partial L/\partial w = 6$ and
$\partial L/\partial b = 2$. Autograd returns 6.0 and 2.0.

**That agreement is the point of the module.** Autograd is not doing anything
you cannot do on paper. It is applying the chain rule mechanically, and its
only real contribution is doing so for millions of parameters without
mistakes.

### The graph

As the forward pass runs, PyTorch records each operation as a node:

```
w ──┐
    ├─[mul]──> step1 ──┐
x ──┘                  ├─[add]──> step2 ──[sub, pow]──> loss
                   b ──┘
```

Every non-leaf tensor carries a `grad_fn` pointing at the operation that made
it (`MulBackward0`, `AddBackward0`, `PowBackward0` — the script prints them).
Chained together, those pointers *are* the graph.

`loss.backward()` starts at the final scalar with a seed derivative of 1 and
walks those links **in reverse**, multiplying local derivatives as it goes,
depositing the result into `.grad` on every leaf that has
`requires_grad=True`. "Backpropagation" is the name of that reverse walk.

The graph is **dynamic**: it is rebuilt every forward pass, so an `if`
statement in your model can route control differently on every example. This
"define-by-run" design is PyTorch's core distinguishing decision, and it is
why debugging PyTorch feels like debugging Python.

### `requires_grad`: parameters vs data

```python
w = torch.tensor(2.0, requires_grad=True)   # a parameter — we will move it
x = torch.tensor(3.0)                       # data — fixed, given to us
```

We do not want ∂L/∂x. The input is not something we can change. The flag
propagates forward automatically: any tensor computed from a
`requires_grad=True` tensor also requires grad, which is how the graph knows
which branches to keep.

## Why backprop rather than finite differences

The definition of a derivative gives you a perfectly good numerical method:

$$f'(w) \approx \frac{f(w+h) - f(w-h)}{2h}$$

Section 8 uses it and matches autograd to eight decimal places. So why not
train this way?

**Cost.** Each finite difference needs 2 forward passes and gives you *one*
number. Our tiny model has 5,890 parameters, so one gradient would cost 11,780
forward passes. Backpropagation computes **all 5,890 derivatives in a single
backward pass**, costing roughly the same as one forward pass.

That is O(1) versus O(number of parameters) — and it is not a constant-factor
optimisation, it is the difference between deep learning existing and not.
GPT-scale models have hundreds of billions of parameters; finite differences
would need hundreds of billions of forward passes per step.

This is why *reverse-mode* automatic differentiation is the algorithm of the
field. (Forward-mode AD exists, is cheaper when you have few inputs and many
outputs, and is useless here because we have millions of inputs and a single
scalar output.)

Finite differences remain valuable for exactly one thing: **verifying** a
hand-written backward pass. That is what `torch.autograd.gradcheck` is for, and
Section 8 shows both the hand-rolled version and the library one.

## The gradient of a sparse input

The most instructive number the script prints:

> Of 588 vocabulary columns, exactly 20 have a non-zero gradient.
> Number of distinct tokens present in this 4-document batch: 20.

Why they must be equal:

$$\frac{\partial L}{\partial W_{c,i}} = \sum_{\text{batch}} \frac{\partial L}{\partial \text{logit}_c} \cdot x_i$$

If token *i* never appears in the batch, $x_i = 0$ for every row, so the
gradient is exactly zero. **A weight that had no effect on the output cannot
be blamed for the loss.**

This is not a quirk of our data; it is the general principle. Gradient flows
backwards along the same paths that activation flowed forwards. Where nothing
went forward, nothing comes back. It is also the reason embedding layers use
sparse gradients, and the reason a rarely-seen token's weight barely moves
during training.

## The identity worth memorising

For softmax + cross-entropy, the gradient with respect to the logits is:

$$\frac{\partial L}{\partial \text{logits}} = \text{softmax}(\text{logits}) - \text{onehot}(y)$$

Section 5 verifies this numerically against autograd (max difference ~5e-9).

In words: **the gradient on each logit is the probability the model assigned,
minus the probability it should have assigned.** Every messy exponential and
logarithm cancels, leaving pure "predicted minus actual".

The consequences are worth internalising:

| Situation | p(true class) | Gradient on true logit | Effect |
|---|---|---|---|
| Confidently correct | 0.99 | −0.01 | Almost no update — nothing to fix |
| Uncertain | 0.10 | −0.90 | Large push toward the right answer |
| Confidently wrong | 0.01 | −0.99 | Maximum push |

The model automatically spends its learning capacity on the examples it is
getting wrong. Nobody designed that behaviour in; it falls out of the algebra.

This identity is also why PyTorch's `cross_entropy` takes **logits, not
probabilities**. Fusing softmax and the log into one operation lets it use
this clean closed form and the numerically stable log-sum-exp trick. Applying
`softmax` yourself and then `F.nll_loss(torch.log(p), y)` is mathematically
identical and numerically worse. **Never put a softmax at the end of a model
you are going to train with `CrossEntropyLoss`.** It is one of the most common
beginner mistakes, it does not raise an error, and it quietly hurts training.

## `ln(C)`: the sanity check to memorise

An untrained C-class classifier should have an initial loss of about
$\ln(C)$, because it assigns roughly equal probability $1/C$ to every class,
and $-\ln(1/C) = \ln(C)$.

For our 10 classes, $\ln(10) = 2.303$. The script prints 2.317. 

If your initial loss is much larger, something is broken *before* training
starts — labels misaligned, weights initialised too large, a stray softmax.
Checking this one number takes five seconds and has saved countless people
entire days.

## Two footguns the script triggers on purpose

### `zero_grad()`

PyTorch **accumulates** into `.grad` with `+=` rather than overwriting.
Section 6 calls `backward()` twice and shows the gradient exactly doubling.

The accumulation is deliberate — it lets you sum gradients across several
small batches to simulate one large batch when memory is tight (gradient
accumulation is standard practice in LLM training). But it means that if you
forget `zero_grad()`, step N uses the sum of every gradient since the start of
training. Your loss diverges, nothing raises, and the cause is invisible.
**This is the classic PyTorch bug.**

Note also that since PyTorch 2.0, `zero_grad()` defaults to
`set_to_none=True`: it replaces `.grad` with `None` instead of a zero tensor.
Faster, and it distinguishes "no gradient arrived" from "the gradient was
zero" — but it means `p.grad[0]` raises `TypeError` right after you zero.

### `torch.no_grad()`

```python
with torch.no_grad():
    for parameter in model.parameters():
        parameter -= learning_rate * parameter.grad
```

Updating the weights is *bookkeeping*, not part of the function being
differentiated. Recording it would build a graph across training steps that
grows without bound. `no_grad()` turns recording off. Without it you get
`a leaf Variable that requires grad is being used in an in-place operation`.

The related tool is `.detach()`, which cuts a single tensor out of the graph
while `no_grad()` disables recording for a whole block.

## `nn.Linear` stores its weight transposed

Module 3 wrote `X @ W + b` with `W` of shape `(588, 10)`. `nn.Linear(588, 10)`
stores `weight` with shape `(10, 588)` — `(out_features, in_features)` — and
computes `x @ W.T + b`.

Same mathematics, different storage convention (it is the layout that makes
the matmul kernels fastest). It matters the moment you inspect weights by
hand, which we do: `weight[class_index, token_index]`, class first.

---

## Check your understanding

1. Why does `x` not have `requires_grad=True` in Section 1?
2. `w.grad` is +6.0. Do we increase or decrease `w`, and why?
3. Only 20 of 588 weight columns had non-zero gradients. What would have to
   be true of the batch for all 588 to be non-zero?
4. Your classifier has 100 classes and the initial loss is 9.2. Is that a
   problem? (What is `ln(100)`?)
5. You add `nn.Softmax(dim=1)` as the final layer and keep using
   `CrossEntropyLoss`. Nothing errors. What have you actually done?
6. You delete `optimizer.zero_grad()` from a training loop. Describe the shape
   of the loss curve you would expect to see.

---

## For Additional Learning

**The original sources**

- David Rumelhart, Geoffrey Hinton, Ronald Williams, *Learning representations
  by back-propagating errors*, Nature 323, 533–536 (1986) —
  <https://www.nature.com/articles/323533a0>. The paper that made backprop
  known. Short and readable.
- Seppo Linnainmaa's 1970 master's thesis is the usually-credited first
  description of reverse-mode AD; Jürgen Schmidhuber's history of the idea is
  at <https://people.idsia.ch/~juergen/who-invented-backpropagation.html>.

**The best explanations available**

- Andrej Karpathy, *The spelled-out intro to neural networks and
  backpropagation: building micrograd* —
  <https://www.youtube.com/watch?v=VMj-3S1tku0>. Two and a half hours building
  a working autograd engine from nothing. If you watch one thing from this
  entire course, watch this.
- Andrej Karpathy, *Yes you should understand backprop* —
  <https://karpathy.medium.com/yes-you-should-understand-backprop-e2f06eab496b>
- Chris Olah, *Calculus on Computational Graphs: Backpropagation* —
  <https://colah.github.io/posts/2015-08-Backprop/>. The clearest treatment of
  why reverse-mode is cheap and forward-mode is not.
- 3Blue1Brown, *Neural networks* series, especially Ch. 3 "What is
  backpropagation really doing?" and Ch. 4 "Backpropagation calculus" —
  <https://www.3blue1brown.com/topics/neural-networks>

**PyTorch specifics**

- PyTorch, *A Gentle Introduction to torch.autograd* —
  <https://pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html>
- PyTorch, *Autograd mechanics* (notes) —
  <https://pytorch.org/docs/stable/notes/autograd.html>. Covers
  `requires_grad` propagation, in-place operation rules, and `no_grad`.
- PyTorch, *torch.autograd.gradcheck* —
  <https://pytorch.org/docs/stable/generated/torch.autograd.gradcheck.html>
- PyTorch, *Extending PyTorch* (writing a custom `autograd.Function`) —
  <https://pytorch.org/docs/stable/notes/extending.html>. The situation where
  gradcheck stops being a curiosity and becomes essential.

**Softmax, cross-entropy and the identity in Section 5**

- Stanford CS231n, *Linear classification: SVM, Softmax* —
  <https://cs231n.github.io/linear-classify/>, and the gradient derivation in
  <https://cs231n.github.io/optimization-2/>.
- Eli Bendersky, *The Softmax function and its derivative* —
  <https://eli.thegreenplace.net/2016/the-softmax-function-and-its-derivative/>.
  A careful step-by-step derivation of the identity we verified numerically.
- Michael Nielsen, *Neural Networks and Deep Learning*, Chapter 3 on the
  cross-entropy cost — <http://neuralnetworksanddeeplearning.com/chap3.html>.
  Explains why cross-entropy trains faster than squared error.

**Automatic differentiation as a field**

- Atılım Güneş Baydin et al., *Automatic Differentiation in Machine Learning:
  a Survey* (JMLR 2018) — <https://arxiv.org/abs/1502.05767>. The forward-mode
  vs reverse-mode distinction, done properly.
