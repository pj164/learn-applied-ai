"""
MODULE 4 -- One layer, and what autograd is actually computing
==============================================================

CONCEPT THIS MODULE TEACHES: *automatic differentiation*. This is the idea
that makes deep learning possible, and it is worth slowing down for.

We are going to build the SMALLEST useful model -- a single `nn.Linear` layer,
which is just Module 3's `X @ W + b` with the weights marked as learnable --
and then take autograd apart:

  1. A single scalar neuron, differentiated BY HAND on paper, then checked
     against autograd. If these two numbers agree, autograd is not magic.
  2. The computational graph that PyTorch builds behind your back.
  3. nn.Linear: the same thing, packaged.
  4. Reading the gradient of a real loss and understanding WHICH entries are
     non-zero and why.
  5. The softmax/cross-entropy gradient identity, verified numerically.
  6. Gradient accumulation, and why `zero_grad()` exists.
  7. ONE manual gradient-descent step, showing the loss go down.
  8. A finite-difference gradient check -- the definition of a derivative,
     compared against what autograd produced.

There is still NO training loop here. We take exactly one step, deliberately,
so that Module 5's loop is a thing you assemble from parts you already trust.

Run it:

    uv run python module_4_single_neuron_autograd.py

Read module_4_concept_notes.md for the theory of backpropagation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from module_1_dataset import CATEGORIES
from module_3_tensors import get_tensors


def main() -> None:
    print("=" * 72)
    print("MODULE 4: A SINGLE LAYER AND AUTOGRAD")
    print("=" * 72)

    torch.manual_seed(0)   # reproducible weight initialisation

    # ===================================================================
    # 1. ONE SCALAR NEURON, DIFFERENTIATED BY HAND
    # ===================================================================
    print("\n" + "-" * 72)
    print("1. THE SMALLEST POSSIBLE EXAMPLE -- hand-derived vs autograd")
    print("-" * 72)

    # Three scalars. `requires_grad=True` is the switch that says: "this is a
    # PARAMETER I intend to learn; record every operation applied to it so a
    # derivative with respect to it can be computed later."
    #
    # Note that `x` does NOT require grad. It is data, not a parameter. We do
    # not want to know how the loss changes if the input changes -- we want to
    # know how it changes if the WEIGHTS change, because the weights are what
    # we are allowed to move.
    w = torch.tensor(2.0, requires_grad=True)
    b = torch.tensor(-1.0, requires_grad=True)
    x = torch.tensor(3.0)                        # input: no grad
    target = torch.tensor(4.0)                   # what we wish the output were

    # The forward pass: compute a prediction and how wrong it is.
    prediction = w * x + b                       # = 2*3 + (-1) = 5
    loss = (prediction - target) ** 2            # = (5 - 4)^2 = 1

    print(f"  w = {w.item()}, b = {b.item()}, x = {x.item()}, target = {target.item()}")
    print(f"  prediction = w*x + b        = {prediction.item()}")
    print(f"  loss       = (pred-target)^2 = {loss.item()}")

    # Now the calculus, done by hand. With L = (wx + b - t)^2, the chain rule
    # gives, writing e = (wx + b - t) for the error:
    #
    #     dL/dw = 2*e * d(wx+b-t)/dw = 2*e*x
    #     dL/db = 2*e * d(wx+b-t)/db = 2*e*1
    #
    error = prediction.item() - target.item()
    manual_dw = 2 * error * x.item()
    manual_db = 2 * error * 1.0
    print(f"\n  BY HAND (chain rule):")
    print(f"    e = pred - target = {error}")
    print(f"    dL/dw = 2*e*x = 2*{error}*{x.item()} = {manual_dw}")
    print(f"    dL/db = 2*e*1 = {manual_db}")

    # And now autograd. `.backward()` walks the graph from `loss` back to every
    # leaf tensor with requires_grad=True, and deposits the derivative in
    # that tensor's `.grad` attribute.
    loss.backward()

    print(f"\n  BY AUTOGRAD (loss.backward()):")
    print(f"    w.grad = {w.grad.item()}")
    print(f"    b.grad = {b.grad.item()}")
    assert abs(w.grad.item() - manual_dw) < 1e-6
    assert abs(b.grad.item() - manual_db) < 1e-6
    print("    MATCH. Autograd is applying the chain rule, nothing more.")

    print("\n  What the numbers MEAN:")
    print(f"    w.grad = {w.grad.item()} says: increasing w by a tiny amount h increases")
    print(f"    the loss by about {w.grad.item()}*h. We want the loss to go DOWN,")
    print(f"    so we move w in the OPPOSITE direction of its gradient.")
    print("    That single sentence is all of gradient descent.")

    # ===================================================================
    # 2. THE COMPUTATIONAL GRAPH
    # ===================================================================
    print("\n" + "-" * 72)
    print("2. THE GRAPH PYTORCH BUILT WHILE YOU WEREN'T LOOKING")
    print("-" * 72)

    w2 = torch.tensor(2.0, requires_grad=True)
    b2 = torch.tensor(-1.0, requires_grad=True)
    step1 = w2 * x            # multiplication node
    step2 = step1 + b2        # addition node
    step3 = (step2 - target) ** 2   # subtraction, then power node

    # Every non-leaf tensor carries a `grad_fn`: the operation that produced
    # it. Chained together, these ARE the computational graph -- it is built
    # dynamically, as the forward pass runs, and it is what backward() walks.
    print(f"  step1 = w*x        -> grad_fn = {step1.grad_fn}")
    print(f"  step2 = step1 + b  -> grad_fn = {step2.grad_fn}")
    print(f"  step3 = (..)**2    -> grad_fn = {step3.grad_fn}")
    print(f"  w2 is a leaf       -> grad_fn = {w2.grad_fn}, is_leaf = {w2.is_leaf}")
    print("\n  backward() starts at the final scalar and walks these grad_fn links")
    print("  in reverse, multiplying local derivatives as it goes. 'Backprop' is")
    print("  the name for that reverse walk.")

    print(f"\n  requires_grad propagates FORWARD automatically:")
    print(f"    x.requires_grad     = {x.requires_grad}   (data)")
    print(f"    w2.requires_grad    = {w2.requires_grad}   (parameter)")
    print(f"    step2.requires_grad = {step2.requires_grad}   (touched a parameter, so it inherits)")

    # ===================================================================
    # 3. nn.Linear -- the same thing, packaged
    # ===================================================================
    print("\n" + "-" * 72)
    print("3. nn.Linear -- 598 inputs -> 10 category scores")
    print("-" * 72)

    bundle = get_tensors()
    X_train, y_train, train_rows = bundle["train"]
    vocabulary = bundle["vocabulary"]
    n_features = X_train.shape[1]
    n_classes = len(CATEGORIES)

    # THE SMALLEST REAL MODEL: one linear layer, no hidden layers, no
    # activation function. Mathematically identical to Module 3's `X @ W + b`,
    # with two differences that matter:
    #   - the weight and bias are nn.Parameter, so requires_grad=True already
    #   - the layer registers them so an optimiser can find them
    layer = nn.Linear(in_features=n_features, out_features=n_classes)

    print(f"  layer            = {layer}")
    print(f"  layer.weight     : shape={tuple(layer.weight.shape)} requires_grad={layer.weight.requires_grad}")
    print(f"  layer.bias       : shape={tuple(layer.bias.shape)}   requires_grad={layer.bias.requires_grad}")
    total = sum(p.numel() for p in layer.parameters())
    print(f"  total parameters = {total:,}  ({n_features}*{n_classes} weights + {n_classes} biases)")

    print("\n  NOTE THE TRANSPOSE. nn.Linear stores weight as (out_features,")
    print(f"  in_features) = {tuple(layer.weight.shape)}, not {(n_features, n_classes)}, and computes")
    print("  y = x @ W.T + b internally. Module 3 wrote it the other way round.")
    print("  Same maths, different storage convention -- and a classic source of")
    print("  confusion when you inspect weights by hand, as we are about to.")

    # ===================================================================
    # 4. THE FORWARD PASS AND THE GRADIENT OF A REAL LOSS
    # ===================================================================
    print("\n" + "-" * 72)
    print("4. A REAL FORWARD AND BACKWARD PASS")
    print("-" * 72)

    # Use a small batch so the gradient structure is easy to inspect.
    batch_X = X_train[:4]
    batch_y = y_train[:4]

    logits = layer(batch_X)          # calling the layer runs its forward()
    print(f"  batch_X {tuple(batch_X.shape)} -> logits {tuple(logits.shape)}")
    print("  'logits' is the standard name for raw, unnormalised scores: any real")
    print("  number, no constraint to sum to 1. Turning them into probabilities is")
    print("  softmax's job, and cross_entropy does it internally.")

    loss = F.cross_entropy(logits, batch_y)
    print(f"\n  loss = F.cross_entropy(logits, batch_y) = {loss.item():.4f}")
    # A useful sanity number to memorise: an untrained C-class classifier
    # should start near ln(C), because it assigns roughly equal probability to
    # every class. If your initial loss is far from ln(C), something is wrong.
    print(f"  Expected initial loss for {n_classes} classes = ln({n_classes}) = "
          f"{torch.log(torch.tensor(float(n_classes))).item():.4f}")
    print("  ^ MEMORISE THIS CHECK. An untrained classifier should start at ln(C).")
    print("    A much larger initial loss means your initialisation or your label")
    print("    encoding is broken, and you will save yourself hours by noticing now.")

    loss.backward()

    print(f"\n  After loss.backward():")
    print(f"    layer.weight.grad shape = {tuple(layer.weight.grad.shape)}  "
          f"(one gradient per weight -- the SAME shape as the weight)")
    print(f"    layer.bias.grad shape   = {tuple(layer.bias.grad.shape)}")

    # THE INSIGHT OF THIS MODULE. The input is a sparse bag-of-words: only a
    # handful of the 598 columns are non-zero for these 4 documents. The
    # gradient of the weight w.r.t. a token that never appeared in the batch
    # is exactly zero -- because that weight had no effect on the output, so
    # changing it cannot change the loss.
    nonzero_cols = (layer.weight.grad.abs().sum(dim=0) > 0).sum().item()
    used_tokens = (batch_X.sum(dim=0) > 0).sum().item()
    print(f"\n  Of {n_features} vocabulary columns, exactly {nonzero_cols} have a non-zero gradient.")
    print(f"  Number of distinct tokens present in this 4-document batch: {used_tokens}.")
    assert nonzero_cols == used_tokens
    print("  THEY ARE THE SAME NUMBER, and that is not a coincidence:")
    print("    dL/dW[c, i] = sum over the batch of (dL/dlogit_c) * x_i")
    print("  If token i never appears, x_i is 0 for every row, so the gradient is 0.")
    print("  A weight that did not influence the output cannot be blamed for the loss.")

    # Look at the actual gradient for one informative token.
    index_to_token = {v: k for k, v in vocabulary.items()}
    hot = torch.nonzero(batch_X[0], as_tuple=True)[0]
    token_idx = hot[0].item()
    true_class = batch_y[0].item()
    print(f"\n  Zoom in. Batch row 0 is {train_rows[0].description!r}")
    print(f"  true category = {CATEGORIES[true_class]!r} (class {true_class})")
    print(f"  Gradients for the token {index_to_token[token_idx]!r} (column {token_idx}), per class:")
    for c in range(n_classes):
        g = layer.weight.grad[c, token_idx].item()
        marker = "  <- the TRUE class" if c == true_class else ""
        print(f"    d loss / d W[{CATEGORIES[c]:<24}, {index_to_token[token_idx]}] = {g:+.5f}{marker}")
    print("  The true class has a NEGATIVE gradient -- descent will INCREASE that")
    print("  weight. Every other class has a positive gradient and will be pushed")
    print("  down. The model is being taught: 'when you see this token, favour")
    print("  this category and disfavour the rest'.")

    # ===================================================================
    # 5. THE SOFTMAX / CROSS-ENTROPY GRADIENT IDENTITY
    # ===================================================================
    print("\n" + "-" * 72)
    print("5. VERIFYING THE FAMOUS IDENTITY:  dL/dlogits = softmax(logits) - onehot(y)")
    print("-" * 72)

    # This is the single most quoted result in classification, and you can
    # check it in five lines. We ask autograd for the gradient with respect to
    # the LOGITS (not the weights) and compare with the closed form.
    logits2 = layer(batch_X).detach().requires_grad_(True)
    loss2 = F.cross_entropy(logits2, batch_y)
    loss2.backward()

    probs = F.softmax(logits2, dim=1)                       # (4, 10)
    onehot = F.one_hot(batch_y, num_classes=n_classes).float()
    # cross_entropy averages over the batch by default, so the closed form
    # must be divided by the batch size to match.
    closed_form = (probs - onehot) / batch_y.shape[0]

    max_diff = (logits2.grad - closed_form).abs().max().item()
    print(f"  max |autograd - closed form| = {max_diff:.2e}")
    assert max_diff < 1e-6
    print("  MATCH (to floating-point precision).")
    print("\n  Read the identity in words: the gradient on each logit is simply")
    print("  'the probability the model assigned' minus 'the probability it should")
    print("  have assigned' (1 for the correct class, 0 otherwise). A confident")
    print("  correct prediction gives a near-zero gradient -- no correction needed.")
    print("  A confident WRONG prediction gives a gradient near 1 -- a large shove.")
    print(f"\n  Row 0: p(true class) = {probs[0, true_class].item():.4f}, "
          f"so its logit gradient = {logits2.grad[0, true_class].item():+.4f}")

    # ===================================================================
    # 6. GRADIENT ACCUMULATION AND zero_grad()
    # ===================================================================
    print("\n" + "-" * 72)
    print("6. WHY EVERY TRAINING LOOP CALLS zero_grad()")
    print("-" * 72)

    probe = nn.Linear(n_features, n_classes)
    F.cross_entropy(probe(batch_X), batch_y).backward()
    first = probe.bias.grad.clone()          # .clone() or we would alias it
    F.cross_entropy(probe(batch_X), batch_y).backward()
    second = probe.bias.grad.clone()

    print(f"  bias.grad after 1st backward: {first[:4].tolist()}")
    print(f"  bias.grad after 2nd backward: {second[:4].tolist()}")
    print(f"  Is the second exactly twice the first? "
          f"{torch.allclose(second, 2 * first)}")
    print("\n  PyTorch ACCUMULATES (+=) into .grad rather than overwriting it.")
    print("  That is a deliberate feature -- it lets you sum gradients over")
    print("  several small batches to simulate one large batch on limited memory.")
    print("  But it means that if you forget zero_grad(), step N is updated using")
    print("  the sum of every gradient since the beginning of time. Your loss will")
    print("  diverge and the cause is invisible. This is THE classic PyTorch bug.")

    # A wrinkle worth knowing: since PyTorch 2.0, zero_grad() defaults to
    # set_to_none=True, which REPLACES .grad with None rather than filling it
    # with zeros. It is faster (no memory to write) and it makes "this
    # parameter received no gradient" distinguishable from "its gradient was
    # genuinely zero". The practical consequence: after zero_grad(), code like
    # `p.grad[:4]` raises TypeError because you are indexing None.
    probe.zero_grad()
    print(f"\n  After probe.zero_grad():                  bias.grad = {probe.bias.grad}")
    print("  ^ None, not zeros! Since PyTorch 2.0 zero_grad() defaults to")
    print("    set_to_none=True: it drops the tensor instead of filling it with")
    print("    zeros. Faster, and it distinguishes 'no gradient arrived' from")
    print("    'the gradient was exactly zero'.")

    F.cross_entropy(probe(batch_X), batch_y).backward()
    probe.zero_grad(set_to_none=False)
    print(f"  After zero_grad(set_to_none=False):       bias.grad = "
          f"{probe.bias.grad[:4].tolist()}")
    print("  ^ the old behaviour, if you ever need to inspect a zeroed gradient.")

    # ===================================================================
    # 7. ONE MANUAL GRADIENT DESCENT STEP
    # ===================================================================
    print("\n" + "-" * 72)
    print("7. TAKING EXACTLY ONE STEP, BY HAND")
    print("-" * 72)

    step_model = nn.Linear(n_features, n_classes)
    learning_rate = 0.5

    before = F.cross_entropy(step_model(batch_X), batch_y)
    step_model.zero_grad()
    before.backward()

    # The update rule, written out in full:  p <- p - lr * dL/dp
    #
    # `torch.no_grad()` disables graph recording. We are modifying the
    # parameters, and we do NOT want that modification recorded as part of the
    # computation to be differentiated -- it is bookkeeping, not maths.
    # Forgetting it gives "a leaf Variable that requires grad is being used in
    # an in-place operation", another error worth recognising.
    with torch.no_grad():
        for parameter in step_model.parameters():
            parameter -= learning_rate * parameter.grad

    after = F.cross_entropy(step_model(batch_X), batch_y)

    print(f"  learning rate = {learning_rate}")
    print(f"  loss before one step : {before.item():.4f}")
    print(f"  loss after  one step : {after.item():.4f}")
    print(f"  change               : {after.item() - before.item():+.4f}")
    assert after.item() < before.item()
    print("\n  The loss went DOWN. That is the entire algorithm. Module 5 wraps")
    print("  this in a `for` loop over batches and epochs, and swaps the hand-")
    print("  written update for torch.optim.Adam -- but nothing conceptually new")
    print("  is added. If you understand these six lines, you understand training.")

    # ===================================================================
    # 8. FINITE-DIFFERENCE GRADIENT CHECK
    # ===================================================================
    print("\n" + "-" * 72)
    print("8. GRADIENT CHECK -- autograd vs the definition of a derivative")
    print("-" * 72)

    # The definition of a derivative is a limit of a ratio:
    #     f'(w) ~= (f(w + h) - f(w - h)) / (2h)     for small h
    # If autograd's answer matches this, autograd is provably right (and if it
    # ever disagrees, you have a bug in a custom backward function).
    #
    # We work in float64 here because float32 has only ~7 significant digits,
    # and subtracting two nearly-equal numbers destroys most of them.
    check = nn.Linear(n_features, n_classes).double()
    Xd, yd = batch_X.double(), batch_y

    check.zero_grad()
    F.cross_entropy(check(Xd), yd).backward()

    h = 1e-6
    print(f"  {'class':<26} {'token':<12} {'autograd':>12} {'finite diff':>14} {'rel err':>10}")
    hot_cols = torch.nonzero(Xd.sum(dim=0), as_tuple=True)[0][:5]
    for col in hot_cols.tolist():
        row = int(yd[0].item())
        analytic = check.weight.grad[row, col].item()

        with torch.no_grad():
            original = check.weight[row, col].item()
            check.weight[row, col] = original + h
            loss_plus = F.cross_entropy(check(Xd), yd).item()
            check.weight[row, col] = original - h
            loss_minus = F.cross_entropy(check(Xd), yd).item()
            check.weight[row, col] = original          # always restore!

        numeric = (loss_plus - loss_minus) / (2 * h)
        rel = abs(analytic - numeric) / max(abs(analytic), abs(numeric), 1e-12)
        print(f"  {CATEGORIES[row]:<26} {index_to_token[col]:<12} "
              f"{analytic:>12.8f} {numeric:>14.8f} {rel:>10.2e}")

    print("\n  The two columns agree to ~6 decimal places. Autograd is not an")
    print("  approximation of the derivative -- it computes the exact analytic")
    print("  derivative via the chain rule. It is the FINITE DIFFERENCE that is")
    print("  the approximation here.")
    print("\n  So why not just use finite differences to train? Cost. Each finite")
    print(f"  difference needs 2 forward passes for ONE parameter. This tiny model")
    print(f"  has {total:,} parameters, so one 'gradient' would cost {2*total:,} forward")
    print("  passes. Backpropagation computes ALL of them in a single backward")
    print("  pass costing roughly the same as one forward pass. That ratio --")
    print("  O(1) instead of O(parameters) -- is why deep learning is possible.")

    # --- The library version of the same check ----------------------------
    # We just wrote a finite-difference check by hand, for five weights, to
    # understand what such a check IS. PyTorch ships the industrial version:
    # torch.autograd.gradcheck perturbs EVERY element, handles the float64
    # requirement, picks a sensible step size, and applies proper tolerances.
    print("\n  The library version of exactly the same idea:")

    frozen_bias = check.bias.detach()

    def loss_of_weight(weight: torch.Tensor) -> torch.Tensor:
        """cross-entropy as a pure function of the weight matrix alone."""
        return F.cross_entropy(Xd @ weight.T + frozen_bias, yd)

    W0 = check.weight.detach().clone().requires_grad_(True)
    passed = torch.autograd.gradcheck(loss_of_weight, (W0,), eps=1e-6, atol=1e-5)
    print(f"    torch.autograd.gradcheck(...) -> {passed}")
    print(f"    It checked all {W0.numel():,} weights, not the 5 we printed above.")
    print("    Same concept, industrial implementation -- the recurring pattern of")
    print("    this course. You write it once to understand it, then you use the")
    print("    library forever. You will reach for gradcheck the day you write a")
    print("    custom autograd.Function and need to prove its backward is right.")

    print("\n" + "-" * 72)
    print("HANDOFF TO MODULE 5")
    print("-" * 72)
    print("  We have: a model, a loss, gradients we trust, and one working step.")
    print("  Module 5 puts the step in a loop and lets it run.")


if __name__ == "__main__":
    main()
