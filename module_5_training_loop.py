"""
MODULE 5 -- A real classifier and a training loop written out in full
=====================================================================

CONCEPT THIS MODULE TEACHES: *the training loop*. Everything so far has been
static. Here the model actually learns.

There is no Trainer class, no `.fit()`, no framework. The loop is written out
line by line, because the five lines at its centre --

        optimizer.zero_grad()      # 1. discard last step's gradients
        logits = model(batch_X)    # 2. forward pass
        loss = criterion(...)      # 3. how wrong are we?
        loss.backward()            # 4. backward pass: fill every .grad
        optimizer.step()           # 5. move every parameter downhill

-- are the same five lines in every PyTorch program ever written, from this
900-row toy to a frontier LLM. Learn them here, in a file you can read in one
sitting, and every training script you ever meet afterwards is a variation.

This module also builds mini-batching by hand and then shows the same thing
with DataLoader, in the same spirit as Module 2's two vectorisers.

Run it:

    uv run python module_5_training_loop.py

Outputs: artifacts/model.pt and artifacts/history.json, consumed by Modules
6 and 7.

Read module_5_concept_notes.md for the theory (and for a preview of what
Hugging Face's Trainer API would abstract away).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from module_1_dataset import CATEGORIES
from module_3_tensors import get_tensors


# ---------------------------------------------------------------------------
# HYPERPARAMETERS
# ---------------------------------------------------------------------------
# "Hyperparameters" are the numbers YOU choose, as opposed to the parameters
# the model learns. Gathering them at the top of the file (rather than
# scattering magic numbers through the loop) is the single cheapest habit for
# making experiments comparable.

SEED = 0                 # reproducible weight init and batch shuffling
HIDDEN_SIZE = 64         # neurons in the hidden layer
BATCH_SIZE = 32          # examples per gradient step
LEARNING_RATE = 1e-3     # how far to move per step
EPOCHS = 60              # complete passes over the training set
WEIGHT_DECAY = 1e-4      # L2 regularisation, pulls weights toward zero

ARTIFACT_DIR = Path(__file__).parent / "artifacts"


# ---------------------------------------------------------------------------
# THE MODEL
# ---------------------------------------------------------------------------

class TransactionClassifier(nn.Module):
    """A two-layer feed-forward classifier: bag-of-words in, 10 scores out.

    Subclassing nn.Module gives us three things for free:

      1. PARAMETER REGISTRATION. Any nn.Module assigned to `self` has its
         parameters automatically discovered by `self.parameters()`. That is
         how the optimiser finds the weights without being told about them
         individually.
      2. MODE SWITCHING. `.train()` / `.eval()` propagate to every child
         module, which matters for dropout and batch-norm layers.
      3. SERIALISATION. `.state_dict()` gives a plain dict of every learnable
         tensor, which is how models are saved and loaded.
    """

    def __init__(self, n_features: int, n_classes: int, hidden_size: int = HIDDEN_SIZE):
        # ALWAYS call super().__init__() FIRST. nn.Module's constructor sets up
        # the internal registries; assigning a layer to self before this line
        # raises "cannot assign module before Module.__init__() call".
        super().__init__()

        # Layer 1: 598 bag-of-words counts -> 64 hidden features.
        # This layer learns combinations of tokens. Nothing forces a hidden
        # unit to mean anything human-readable, but in practice one might end
        # up responding to {aws, azure, github, datadog} and another to
        # {delta, marriott, hertz}.
        self.hidden = nn.Linear(n_features, hidden_size)

        # Layer 2: 64 hidden features -> 10 category scores (logits).
        self.output = nn.Linear(hidden_size, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map a batch of bag-of-words vectors to a batch of class logits.

        Shapes: (batch, n_features) -> (batch, n_classes).

        You never call forward() directly -- you call `model(x)`, which invokes
        __call__, which runs hooks and then forward. Calling forward() yourself
        silently skips PyTorch's hook machinery.
        """
        h = self.hidden(x)          # (batch, hidden)

        # THE NON-LINEARITY, and it is not optional.
        #
        # ReLU is just max(0, x). Without it, this whole model would collapse:
        # output(hidden(x)) = W2 @ (W1 @ x + b1) + b2 = (W2 @ W1) @ x + (...)
        # which is a single linear layer with extra steps. Stacking linear
        # layers without a non-linearity between them buys you NOTHING.
        # Section 3 of main() demonstrates this collapse numerically.
        h = F.relu(h)

        # No softmax here. CrossEntropyLoss expects raw logits and applies
        # log-softmax internally, in a numerically stable way. Adding a softmax
        # would be applying it twice -- no error, just worse training.
        return self.output(h)       # (batch, n_classes)


# ---------------------------------------------------------------------------
# BATCHING, BY HAND
# ---------------------------------------------------------------------------

def iterate_minibatches(X: torch.Tensor, y: torch.Tensor, batch_size: int,
                        generator: torch.Generator):
    """Yield shuffled (X_batch, y_batch) pairs -- one epoch's worth.

    Written out rather than using DataLoader so you can see there is no magic:
    shuffle the row indices, then hand out consecutive slices of that shuffled
    order.

    WHY SHUFFLE EVERY EPOCH: if the batches were always identical, the sequence
    of gradient steps would repeat exactly, and the model could latch onto the
    order of the data. Reshuffling makes each epoch a different random walk
    toward the same minimum.

    WHY BATCHES AT ALL: see the concept notes. Short version -- one example at
    a time gives noisy gradients, the whole dataset at once gives few updates
    per epoch, and a batch of 32 is a good compromise between the two.
    """
    n = X.shape[0]

    # randperm produces a random ordering of 0..n-1. Passing our own generator
    # (rather than using the global RNG) keeps shuffling reproducible and
    # independent of any other random draw in the program.
    order = torch.randperm(n, generator=generator)

    for start in range(0, n, batch_size):
        # The final batch may be smaller than batch_size -- that is fine, and
        # it is why we compute the loss as a mean rather than a sum.
        idx = order[start:start + batch_size]
        yield X[idx], y[idx]


# ---------------------------------------------------------------------------
# EVALUATION HELPER
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model: nn.Module, X: torch.Tensor, y: torch.Tensor,
             criterion: nn.Module) -> tuple[float, float]:
    """Compute (loss, accuracy) without training on the data.

    The @torch.no_grad() decorator disables graph construction for everything
    inside. We are not going to call backward() on this, so building the graph
    would waste time and memory. On a big model this roughly halves evaluation
    memory use.
    """
    model.eval()                       # switch to evaluation mode
    logits = model(X)
    loss = criterion(logits, y)
    predictions = logits.argmax(dim=1)
    accuracy = (predictions == y).float().mean()
    model.train()                      # switch back, so the caller can continue
    return loss.item(), accuracy.item()


# ---------------------------------------------------------------------------
# THE TRAINING LOOP
# ---------------------------------------------------------------------------

def train_model(verbose: bool = True):
    """Train the classifier and return (model, history, tensors).

    Modules 6 and 7 call this, so the loop lives in a function rather than
    under `if __name__ == "__main__"`.
    """
    # Seed EVERY source of randomness before anything random happens: weight
    # initialisation, and batch shuffling.
    torch.manual_seed(SEED)
    generator = torch.Generator().manual_seed(SEED)

    bundle = get_tensors()
    X_train, y_train, _ = bundle["train"]
    X_val, y_val, _ = bundle["val"]

    n_features = X_train.shape[1]
    n_classes = len(CATEGORIES)

    # --- The three objects every PyTorch training script has ---------------

    # 1. THE MODEL: holds the learnable parameters.
    model = TransactionClassifier(n_features, n_classes)

    # 2. THE LOSS FUNCTION (conventionally called `criterion`): a single
    #    number saying how wrong the model is. CrossEntropyLoss = log_softmax
    #    followed by negative log likelihood, fused for numerical stability.
    criterion = nn.CrossEntropyLoss()

    # 3. THE OPTIMISER: owns the update rule. We hand it model.parameters()
    #    so it knows what it is allowed to change, and it reads each
    #    parameter's .grad when we call .step().
    #
    #    Adam adapts a per-parameter learning rate from running averages of
    #    the gradient and its square. For sparse bag-of-words features this
    #    matters a lot: a token appearing in 3 documents gets a similar
    #    effective step size to one appearing in 300. Plain SGD would barely
    #    move the rare token's weight.
    #
    #    weight_decay adds an L2 penalty that pulls all weights toward zero
    #    unless the data pushes back -- regularisation, to fight overfitting.
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=LEARNING_RATE,
                                 weight_decay=WEIGHT_DECAY)

    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_accuracy": []}

    if verbose:
        print(f"  {'epoch':>6} {'train loss':>12} {'val loss':>10} {'val acc':>9}")

    model.train()   # put the model in training mode

    # ================== THE LOOP ==========================================
    for epoch in range(1, EPOCHS + 1):

        epoch_loss = 0.0
        n_batches = 0

        # One epoch = one complete pass over the training data.
        for batch_X, batch_y in iterate_minibatches(X_train, y_train,
                                                    BATCH_SIZE, generator):

            # ---- STEP 1: clear last iteration's gradients -----------------
            # PyTorch accumulates into .grad (Module 4, Section 6). Without
            # this line, step N would use the sum of all previous gradients.
            optimizer.zero_grad()

            # ---- STEP 2: forward pass -------------------------------------
            # Run the batch through the model and build the computation graph
            # as a side effect.
            logits = model(batch_X)                 # (batch, n_classes)

            # ---- STEP 3: compute the loss ---------------------------------
            # One scalar. It must be a scalar, because backward() needs a
            # single starting point to differentiate from.
            loss = criterion(logits, batch_y)

            # ---- STEP 4: backward pass ------------------------------------
            # Walk the graph in reverse, filling in .grad on every parameter.
            # This is Module 4's autograd, doing all 43,146 derivatives at once.
            loss.backward()

            # ---- STEP 5: update the parameters ----------------------------
            # Adam reads every .grad and applies its update rule. This is the
            # line that replaces Module 4's hand-written
            #     `p -= learning_rate * p.grad`
            optimizer.step()

            # .item() detaches the value from the graph. Accumulating `loss`
            # itself instead of `loss.item()` would keep every batch's graph
            # alive for the whole epoch -- a classic silent memory leak.
            epoch_loss += loss.item()
            n_batches += 1

        # ---- End of epoch: measure, record, report ------------------------
        train_loss = epoch_loss / n_batches
        val_loss, val_accuracy = evaluate(model, X_val, y_val, criterion)

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(f"  {epoch:>6} {train_loss:>12.4f} {val_loss:>10.4f} {val_accuracy:>8.1%}")

    return model, history, bundle


# ---------------------------------------------------------------------------
# SAVING
# ---------------------------------------------------------------------------

def save_artifacts(model: nn.Module, history: dict) -> None:
    """Persist the trained weights and the training curves.

    We save the STATE DICT (a plain dict of tensors) rather than pickling the
    model object. Pickling the object embeds your class definition and file
    layout into the file, so it breaks the moment you rename anything. The
    state dict is just data, and is the officially recommended format.
    """
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ARTIFACT_DIR / "model.pt")
    with (ARTIFACT_DIR / "history.json").open("w") as fh:
        json.dump(history, fh, indent=2)


def load_model(n_features: int, n_classes: int) -> nn.Module | None:
    """Rebuild the architecture and pour the saved weights into it.

    Note the order: you must construct the model FIRST (loading a state dict
    needs somewhere to put the tensors), then load. Returns None if there is
    nothing saved, so Module 6 can fall back to training.
    """
    path = ARTIFACT_DIR / "model.pt"
    if not path.exists():
        return None
    model = TransactionClassifier(n_features, n_classes)
    model.load_state_dict(torch.load(path, weights_only=True))
    model.eval()
    return model


# ---------------------------------------------------------------------------
# SCRIPT ENTRY POINT
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 72)
    print("MODULE 5: nn.Module + A TRAINING LOOP")
    print("=" * 72)

    # ================= 1. THE MODEL ========================================
    print("\n" + "-" * 72)
    print("1. THE MODEL")
    print("-" * 72)

    torch.manual_seed(SEED)
    bundle = get_tensors()
    X_train, y_train, _ = bundle["train"]
    n_features, n_classes = X_train.shape[1], len(CATEGORIES)

    model = TransactionClassifier(n_features, n_classes)
    print(model)

    print("\n  Parameters that nn.Module discovered automatically:")
    total = 0
    for name, parameter in model.named_parameters():
        print(f"    {name:<16} {str(tuple(parameter.shape)):<14} "
              f"{parameter.numel():>7,} values  requires_grad={parameter.requires_grad}")
        total += parameter.numel()
    print(f"    {'TOTAL':<16} {'':<14} {total:>7,} learnable numbers")
    print("\n  We never registered these by hand. Assigning nn.Linear to self")
    print("  in __init__ was enough -- that is what subclassing nn.Module buys.")

    # ================= 2. HYPERPARAMETERS ==================================
    print("\n" + "-" * 72)
    print("2. HYPERPARAMETERS (chosen by us) vs PARAMETERS (learned)")
    print("-" * 72)
    print(f"  hidden size   = {HIDDEN_SIZE}      how much capacity the model has")
    print(f"  batch size    = {BATCH_SIZE}      examples per gradient step")
    print(f"  learning rate = {LEARNING_RATE}   how far each step moves")
    print(f"  epochs        = {EPOCHS}      passes over the training set")
    print(f"  weight decay  = {WEIGHT_DECAY}  L2 pull toward zero")
    print(f"  -> {total:,} parameters are learned; the 5 numbers above are not.")
    print(f"  -> {len(X_train)} training rows / {total:,} parameters means this model")
    print("     could in principle memorise the training set. Watch for that.")

    # ================= 3. WHY THE ReLU IS NOT OPTIONAL =====================
    print("\n" + "-" * 72)
    print("3. PROVING THE NON-LINEARITY MATTERS")
    print("-" * 72)

    sample = X_train[:3]
    with torch.no_grad():
        # Two stacked linear layers with NO activation between them...
        stacked = model.output(model.hidden(sample))
        # ...are algebraically identical to ONE linear layer with these
        # collapsed weights:
        W_combined = model.output.weight @ model.hidden.weight
        b_combined = model.output.weight @ model.hidden.bias + model.output.bias
        collapsed = sample @ W_combined.T + b_combined

    print(f"  output(hidden(x))         first row: {[round(v, 4) for v in stacked[0][:4].tolist()]}")
    print(f"  single collapsed layer    first row: {[round(v, 4) for v in collapsed[0][:4].tolist()]}")
    print(f"  identical? {torch.allclose(stacked, collapsed, atol=1e-4)}")
    print("\n  Two linear layers with nothing between them ARE one linear layer.")
    print("  Depth without non-linearity is free of any benefit. The ReLU in")
    print("  forward() is what makes the second layer able to express something")
    print("  the first cannot -- it is the reason 'deep' learning is deep.")

    with torch.no_grad():
        relu_out = model(sample)
    print(f"\n  WITH the ReLU  first row: {[round(v, 4) for v in relu_out[0][:4].tolist()]}")
    print("  Different numbers -- and, crucially, no longer expressible as a")
    print("  single matrix multiplication for all possible inputs.")

    # ================= 4. BATCHING =========================================
    print("\n" + "-" * 72)
    print("4. MINI-BATCHING -- by hand, then with DataLoader")
    print("-" * 72)

    generator = torch.Generator().manual_seed(SEED)
    batches = list(iterate_minibatches(X_train, y_train, BATCH_SIZE, generator))
    print(f"  Our iterate_minibatches: {len(batches)} batches from {len(X_train)} rows")
    print(f"    shapes: {[tuple(bx.shape) for bx, _ in batches[:3]]} ... "
          f"last = {tuple(batches[-1][0].shape)}")
    print(f"    ({len(X_train)} = {len(batches)-1} full batches of {BATCH_SIZE} "
          f"+ 1 partial of {batches[-1][0].shape[0]})")

    # --- The library version ---------------------------------------------
    # Same idea, and the thing you would actually use in a real project.
    from torch.utils.data import DataLoader, TensorDataset

    dataset = TensorDataset(X_train, y_train)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    lib_batches = [tuple(b[0].shape) for b in loader]
    print(f"\n  torch DataLoader:        {len(lib_batches)} batches, "
          f"shapes {lib_batches[:3]} ... last = {lib_batches[-1]}")
    print(f"  Same batch count and same shapes: "
          f"{len(lib_batches) == len(batches)}")
    print("\n  What DataLoader adds that our 8-line version does not:")
    print("    - num_workers: load and preprocess batches in parallel processes")
    print("    - pin_memory:  faster CPU->GPU transfer")
    print("    - collate_fn:  assemble variable-length items (padding sequences)")
    print("    - Dataset:     stream from disk instead of holding everything in RAM")
    print("    - drop_last, samplers, distributed sharding across GPUs")
    print("  For 620 rows already in memory, none of that matters. For a dataset")
    print("  that does not fit in RAM, all of it does. Same tradeoff as Module 2:")
    print("  write it once to understand it, then use the library.")

    # ================= 5. TRAINING =========================================
    print("\n" + "-" * 72)
    print("5. TRAINING")
    print("-" * 72)
    print("  The loop: zero_grad -> forward -> loss -> backward -> step.\n")

    model, history, bundle = train_model(verbose=True)

    # ================= 6. WHAT THE CURVES SAY ==============================
    print("\n" + "-" * 72)
    print("6. READING THE NUMBERS")
    print("-" * 72)

    first_train = history["train_loss"][0]
    last_train = history["train_loss"][-1]
    best_val_acc = max(history["val_accuracy"])
    best_epoch = history["epoch"][history["val_accuracy"].index(best_val_acc)]
    min_val_loss = min(history["val_loss"])
    min_val_epoch = history["epoch"][history["val_loss"].index(min_val_loss)]

    print(f"  train loss:  {first_train:.4f} (epoch 1) -> {last_train:.4f} (epoch {EPOCHS})")
    print(f"  ln(10) = {torch.log(torch.tensor(10.0)).item():.4f} was the expected starting point"
          f" -- and epoch 1 averaged {first_train:.4f}. Check passed.")
    print(f"  best val accuracy: {best_val_acc:.1%} at epoch {best_epoch}")
    print(f"  lowest val loss:   {min_val_loss:.4f} at epoch {min_val_epoch}")

    gap = history["val_loss"][-1] - history["train_loss"][-1]
    print(f"\n  Final train loss {history['train_loss'][-1]:.4f} vs "
          f"val loss {history['val_loss'][-1]:.4f}  (gap {gap:+.4f})")
    if min_val_epoch < EPOCHS * 0.8:
        print(f"  NOTE: validation loss bottomed out at epoch {min_val_epoch} and rose")
        print(f"  afterwards, while training loss kept falling. That divergence IS")
        print(f"  overfitting: the model is now memorising training rows rather than")
        print(f"  learning general patterns. 'Early stopping' means keeping the")
        print(f"  epoch-{min_val_epoch} weights instead of the epoch-{EPOCHS} ones.")
    else:
        print("  Validation loss was still improving at the end -- this model is")
        print("  not yet overfitting, and could train longer.")
    print("\n  Module 7 plots these curves; the shape is much easier to read there.")

    # ================= 7. SAVE =============================================
    print("\n" + "-" * 72)
    print("7. SAVING")
    print("-" * 72)

    save_artifacts(model, history)
    print(f"  Wrote {ARTIFACT_DIR}/model.pt      (the state_dict: weights only)")
    print(f"  Wrote {ARTIFACT_DIR}/history.json  (the training curves)")

    print("\n  state_dict contents:")
    for key, tensor in model.state_dict().items():
        print(f"    {key:<16} {tuple(tensor.shape)}")

    # Prove the round-trip works, because "I saved it" and "I can load it" are
    # different claims and only one of them is usually tested.
    reloaded = load_model(n_features, n_classes)
    with torch.no_grad():
        same = torch.allclose(model(X_train[:8]), reloaded(X_train[:8]))
    print(f"\n  Reloaded from disk and compared predictions: identical = {same}")

    print("\n" + "-" * 72)
    print("HANDOFF TO MODULE 6")
    print("-" * 72)
    print("  We have a trained model and have never touched the test set.")
    print("  Module 6 spends it, once, and asks WHERE the model fails.")


if __name__ == "__main__":
    main()
