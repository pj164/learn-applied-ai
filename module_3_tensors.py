"""
MODULE 3 -- Tensors: the only data structure PyTorch has
========================================================

CONCEPT THIS MODULE TEACHES: *the tensor*. Everything in PyTorch -- your
inputs, your labels, your model's weights, its predictions, the loss, and the
gradients -- is a tensor. If you understand shapes, dtypes, and devices, you
understand 80% of the error messages you will ever see.

A tensor is an n-dimensional array of numbers with three properties that
matter constantly:

    SHAPE   -- how many elements along each dimension, e.g. (620, 598)
    DTYPE   -- what kind of number, e.g. float32 or int64
    DEVICE  -- which piece of hardware holds the memory, e.g. cpu or cuda:0

Almost every PyTorch bug a beginner hits is one of those three being wrong.
This module deliberately triggers several of those errors on purpose so you
have seen them before they cost you an evening.

NOTE: there is still no learning in this module. We build a random weight
matrix and make random predictions with it, purely to see the shapes flow
through a matrix multiplication. Module 4 introduces gradients; Module 5
introduces training.

Run it:

    uv run python module_3_tensors.py

Read module_3_concept_notes.md for the theory.
"""

from __future__ import annotations

import torch

from module_1_dataset import CATEGORIES
from module_2_vectorization import build_feature_matrices


# ---------------------------------------------------------------------------
# THE HANDOFF FUNCTION -- used by Modules 4-7
# ---------------------------------------------------------------------------

def get_tensors(device: torch.device | None = None):
    """Convert Module 2's plain Python lists into PyTorch tensors.

    Returns a dict of (X, y) tensor pairs for train/val/test, plus the
    vocabulary and the raw rows (handy for printing examples later).

    The two dtype choices below are the important part of this function --
    see the long comments inside.
    """
    data = build_feature_matrices()
    device = device or torch.device("cpu")

    def to_tensors(split_name: str):
        X_list, y_list, rows = data[split_name]

        # FEATURES -> float32.
        #
        # Why float and not int, when these are counts? Because they are about
        # to be multiplied by learned weights, which are real numbers. Neural
        # network arithmetic is floating point end to end.
        #
        # Why 32-bit and not 64? float32 is the universal default in deep
        # learning: half the memory of float64, and GPUs are roughly 30x faster
        # at it. The extra precision of float64 buys nothing when your
        # gradients are noisy estimates anyway. If you ever see
        # "expected Float but found Double", it is because NumPy defaults to
        # float64 and PyTorch defaults to float32.
        X = torch.tensor(X_list, dtype=torch.float32, device=device)

        # LABELS -> int64 (also called `long`).
        #
        # These are class INDICES (0-9), not measurements. PyTorch's
        # CrossEntropyLoss specifically requires int64 targets and will refuse
        # anything else. They are indices into a list, so an integer type is
        # also semantically correct: there is no such thing as class 3.5.
        y = torch.tensor(y_list, dtype=torch.int64, device=device)

        return X, y, rows

    return {
        "vocabulary": data["vocabulary"],
        "train": to_tensors("train"),
        "val": to_tensors("val"),
        "test": to_tensors("test"),
    }


# ---------------------------------------------------------------------------
# SCRIPT ENTRY POINT
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 72)
    print("MODULE 3: TENSORS")
    print("=" * 72)
    print(f"\nPyTorch version: {torch.__version__}")

    # ================= 1. DEVICE ===========================================
    print("\n" + "-" * 72)
    print("1. DEVICE -- where does the memory live?")
    print("-" * 72)

    # The canonical device-selection idiom. Written this way, the same script
    # runs on a laptop and on a GPU box with no changes. This project is small
    # enough that CPU is genuinely faster (moving data to a GPU costs more
    # than the arithmetic saves), but the idiom is worth internalising.
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():   # Apple Silicon
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"  cuda available : {torch.cuda.is_available()}")
    print(f"  mps available  : {torch.backends.mps.is_available()}")
    print(f"  chosen device  : {device}")
    print("  (This project is intentionally CPU-sized -- 900 rows, 598 features.)")

    # ================= 2. CREATING TENSORS =================================
    print("\n" + "-" * 72)
    print("2. CREATING TENSORS FROM MODULE 2'S LISTS")
    print("-" * 72)

    bundle = get_tensors(device)
    X_train, y_train, train_rows = bundle["train"]
    X_val, y_val, _ = bundle["val"]
    X_test, y_test, test_rows = bundle["test"]

    for name, X, y in [("train", X_train, y_train),
                       ("val", X_val, y_val),
                       ("test", X_test, y_test)]:
        print(f"  {name:<6} X: shape={tuple(X.shape)}  dtype={X.dtype}  device={X.device}")
        print(f"  {name:<6} y: shape={tuple(y.shape)}  dtype={y.dtype}  device={y.device}")

    # The single most useful mental model: read a 2-D shape as (rows, columns)
    # = (how many examples, how many features per example).
    n_examples, n_features = X_train.shape
    n_classes = len(CATEGORIES)
    print(f"\n  Reading the shape {tuple(X_train.shape)}:")
    print(f"    dimension 0 = {n_examples} -> one slot per TRANSACTION (the 'batch' dimension)")
    print(f"    dimension 1 = {n_features} -> one slot per VOCABULARY TOKEN (the 'feature' dimension)")
    print(f"  and y_train's shape {tuple(y_train.shape)} is one label per transaction.")
    print(f"  X and y MUST agree on dimension 0: {X_train.shape[0]} == {y_train.shape[0]}")

    # ================= 3. ANATOMY OF A TENSOR ==============================
    print("\n" + "-" * 72)
    print("3. ANATOMY -- shape, dtype, ndim, numel, storage")
    print("-" * 72)

    print(f"  X_train.shape    = {tuple(X_train.shape)}   how many along each dimension")
    print(f"  X_train.ndim     = {X_train.ndim}            how many dimensions (a matrix = 2)")
    print(f"  X_train.numel()  = {X_train.numel()}       total number of scalars stored")
    print(f"  X_train.dtype    = {X_train.dtype}   4 bytes each")
    print(f"  memory           = {X_train.numel() * X_train.element_size() / 1024:.0f} KB")
    print(f"  non-zero entries = {int((X_train != 0).sum())} "
          f"({100 * float((X_train != 0).float().mean()):.1f}% of the tensor)")
    print("  ^ We are storing ~1.4 MB to represent ~2,900 useful numbers. That is")
    print("    the cost of a dense representation, and it is fine at this scale.")

    # ================= 4. INDEXING AND SLICING =============================
    print("\n" + "-" * 72)
    print("4. INDEXING -- pulling one transaction back out")
    print("-" * 72)

    i = 0
    row = X_train[i]           # one row -> a 1-D tensor of length n_features
    label = y_train[i]         # one label -> a 0-dimensional tensor (a scalar)

    print(f"  original text : {train_rows[i].description!r}")
    print(f"  X_train[{i}]    : shape={tuple(row.shape)}  (indexing REMOVES a dimension)")
    print(f"  y_train[{i}]    : shape={tuple(label.shape)}  ndim={label.ndim} -- a 0-D tensor, i.e. a scalar")
    print(f"  y_train[{i}].item() = {label.item()} -> CATEGORIES[{label.item()}] = "
          f"{CATEGORIES[label.item()]!r}")
    print("  (.item() converts a single-element tensor to a plain Python number.")
    print("   It is the correct way to get a value out for printing or logging.)")

    # Boolean masks: the workhorse of tensor filtering.
    vocabulary = bundle["vocabulary"]
    hot = torch.nonzero(row, as_tuple=True)[0]      # indices of non-zero entries
    index_to_token = {v: k for k, v in vocabulary.items()}
    print(f"\n  Non-zero columns of that row: {hot.tolist()}")
    print(f"  Which tokens are those?       {[index_to_token[i] for i in hot.tolist()]}")
    print("  -> the tensor really is Module 2's bag-of-words vector, unchanged.")

    # Slicing keeps the dimension; indexing drops it. This distinction causes
    # a LOT of shape bugs, so see it explicitly:
    print(f"\n  X_train[0]    -> shape {tuple(X_train[0].shape)}     (indexing: 2-D becomes 1-D)")
    print(f"  X_train[0:1]  -> shape {tuple(X_train[0:1].shape)}  (slicing: stays 2-D)")
    print(f"  X_train[:5]   -> shape {tuple(X_train[:5].shape)}  (first 5 examples: a 'batch')")

    # ================= 5. RESHAPING ========================================
    print("\n" + "-" * 72)
    print("5. RESHAPING -- same data, different view")
    print("-" * 72)

    single = X_train[0]
    # A model expects a BATCH of inputs, shape (batch_size, n_features). To
    # classify one transaction you must add a batch dimension of size 1.
    # This is one of the most common beginner errors, and unsqueeze is the fix.
    batched = single.unsqueeze(0)
    print(f"  single.shape                 = {tuple(single.shape)}")
    print(f"  single.unsqueeze(0).shape    = {tuple(batched.shape)}  <- add a batch dimension")
    print(f"  batched.squeeze(0).shape     = {tuple(batched.squeeze(0).shape)}  <- and remove it again")
    # -1 means "work this dimension out for me from the total element count".
    print(f"  X_train.reshape(-1).shape    = {tuple(X_train.reshape(-1).shape)}  "
          f"<- flatten everything ({n_examples}*{n_features})")
    print("  Reshaping never copies or changes data -- it only reinterprets how")
    print("  the same flat block of memory is addressed.")

    # ================= 6. BROADCASTING =====================================
    print("\n" + "-" * 72)
    print("6. BROADCASTING -- how PyTorch aligns mismatched shapes")
    print("-" * 72)

    small = X_train[:4]                       # (4, 598)
    bias = torch.zeros(n_features) + 0.5      # (598,)
    added = small + bias                      # (4, 598) -- bias is REUSED per row

    print(f"  (4, {n_features}) + ({n_features},) -> {tuple(added.shape)}")
    print("  PyTorch lined the shapes up from the RIGHT, saw the bias was missing")
    print("  a leading dimension, and virtually repeated it across all 4 rows.")
    print("  No memory was copied. This is why a bias vector of shape (10,) can")
    print("  be added to a prediction matrix of shape (620, 10) in Module 4.")

    # The failure case, deliberately triggered. Broadcasting only works when
    # each aligned dimension is equal or 1.
    try:
        _ = small + torch.zeros(7)
    except RuntimeError as err:
        print(f"\n  And when it cannot align (deliberate error):")
        print(f"    {err}")

    # ================= 7. THE ONE OPERATION THAT MATTERS ===================
    print("\n" + "-" * 72)
    print("7. MATRIX MULTIPLICATION -- what a linear layer actually is")
    print("-" * 72)

    # `manual_seed` makes the random weights reproducible, exactly like
    # Module 1's random.Random(SEED) made the dataset reproducible.
    torch.manual_seed(0)

    # A weight matrix mapping 598 features -> 10 category scores, and one bias
    # per category. These are RANDOM here -- untrained, meaningless numbers.
    # In Module 4 these same two tensors become learnable parameters.
    W = torch.randn(n_features, n_classes, device=device) * 0.01
    b = torch.zeros(n_classes, device=device)

    # THE CENTRAL LINE OF THIS ENTIRE PROJECT:
    scores = X_train @ W + b

    print(f"  X_train {tuple(X_train.shape)}  @  W {tuple(W.shape)}  +  b {tuple(b.shape)}")
    print(f"                                   =  scores {tuple(scores.shape)}")
    print("\n  Read that shape arithmetic carefully -- it is the whole trick:")
    print(f"    ({n_examples}, {n_features}) @ ({n_features}, {n_classes}) -> ({n_examples}, {n_classes})")
    print(f"    The inner dimensions ({n_features} and {n_features}) must match and CANCEL.")
    print(f"    The outer dimensions ({n_examples} and {n_classes}) survive.")
    print("  Result: one score per (transaction, category) pair. 620 transactions,")
    print("  10 categories, 6,200 scores. That is a classifier's output.")

    # What one row of the output means.
    print(f"\n  scores[0] = the 10 category scores for {train_rows[0].description!r}:")
    for c, s in zip(CATEGORIES, scores[0].tolist()):
        print(f"    {c:<26} {s:+.4f}")

    # argmax turns scores into a prediction: which column is largest?
    # dim=1 means "reduce along the category dimension, one answer per row".
    predictions = scores.argmax(dim=1)
    print(f"\n  scores.argmax(dim=1) -> shape {tuple(predictions.shape)}, one predicted class per row")
    print(f"  predicted: {CATEGORIES[predictions[0].item()]!r}")
    print(f"  actual   : {train_rows[0].category!r}")

    # And the accuracy of these random weights, as a baseline to beat.
    # Comparing two tensors gives a boolean tensor; .float().mean() turns
    # that into a fraction. This exact idiom reappears in Module 6.
    accuracy = (predictions == y_train).float().mean().item()
    print(f"\n  Accuracy with RANDOM, UNTRAINED weights: {accuracy:.1%}")
    print(f"  Random guessing over {n_classes} balanced classes would be {1/n_classes:.1%}.")
    print("  Nothing has been learned yet -- that is Modules 4 and 5. What we have")
    print("  established is that the SHAPES flow correctly from text to prediction.")

    # ================= 8. REDUCTIONS AND `dim` =============================
    print("\n" + "-" * 72)
    print("8. REDUCTIONS -- and the meaning of `dim`")
    print("-" * 72)

    print(f"  X_train.sum()          = {X_train.sum().item():.0f}      "
          f"total tokens in the whole training set")
    print(f"  X_train.sum(dim=1)[:5] = {X_train.sum(dim=1)[:5].tolist()}  "
          f"tokens per transaction")
    print(f"  X_train.sum(dim=0)[:5] = {X_train.sum(dim=0)[:5].tolist()}  "
          f"corpus frequency per token")
    print("\n  RULE: `dim=k` means 'collapse dimension k'. The result has that")
    print("  dimension removed. sum(dim=1) on a (620, 598) tensor gives (620,):")
    print(f"    {tuple(X_train.shape)} --sum(dim=1)--> {tuple(X_train.sum(dim=1).shape)}")
    print(f"    {tuple(X_train.shape)} --sum(dim=0)--> {tuple(X_train.sum(dim=0).shape)}")
    print("  Getting this backwards is THE most common source of silently wrong")
    print("  results in PyTorch -- the code runs, the numbers are nonsense.")

    # Label distribution via bincount, a preview of Module 6's counting.
    print(f"\n  y_train.bincount() = {y_train.bincount().tolist()}")
    print("  (examples per class in the training split -- balanced, as designed)")

    # ================= 9. DTYPE ERRORS, ON PURPOSE =========================
    print("\n" + "-" * 72)
    print("9. THE ERRORS YOU WILL ACTUALLY HIT")
    print("-" * 72)

    # (a) DTYPE MISMATCH. PyTorch will not silently promote one operand to
    # match the other -- it refuses and makes you be explicit. You hit this
    # constantly when data arrives from NumPy, which defaults to float64
    # while PyTorch defaults to float32.
    try:
        _ = X_train @ W.to(torch.float64)
    except RuntimeError as err:
        print(f"  a) dtype mismatch (float32 @ float64):")
        print(f"     {str(err).splitlines()[0]}")
        print(f"     FIX: pick one dtype -- W.float(), or X.double(). float32 is the")
        print(f"          right default for deep learning.")

    # (b) SHAPE MISMATCH. The classic. W is (598, 10); W.T is (10, 598); and
    # (620, 598) @ (10, 598) has no meaning because the inner dimensions
    # (598 and 10) do not match.
    try:
        _ = X_train @ W.T
    except RuntimeError as err:
        print(f"\n  b) shape mismatch (inner dimensions differ):")
        print(f"     {str(err).splitlines()[0]}")
        print(f"     FIX: read the two numbers in the middle. They must be equal.")
        print(f"          Here a stray .T transposed the wrong operand.")

    # (c) WRONG LABEL DTYPE. A preview of Module 5's loss function, and the
    # single most-Googled PyTorch error message. CrossEntropyLoss wants class
    # INDICES, so it demands int64 and rejects float targets outright.
    try:
        _ = torch.nn.functional.cross_entropy(scores, y_train.float())
    except RuntimeError as err:
        print(f"\n  c) wrong label dtype (float targets into cross_entropy):")
        print(f"     {str(err).splitlines()[0]}")
        print(f"     FIX: y.long(). This is why get_tensors() builds labels as int64.")

    print("\n  All three are shape/dtype problems, and all three are diagnosed the")
    print("  same way: print .shape and .dtype of every operand at the point of")
    print("  failure, BEFORE changing any code.")

    # ================= 10. NUMPY BRIDGE ====================================
    print("\n" + "-" * 72)
    print("10. THE NUMPY BRIDGE (needed for scikit-learn and matplotlib)")
    print("-" * 72)

    numpy_view = X_train.cpu().numpy()
    print(f"  X_train.cpu().numpy() -> {type(numpy_view).__name__} "
          f"shape={numpy_view.shape} dtype={numpy_view.dtype}")
    print("  Module 6 uses this to hand predictions to sklearn's metrics, and")
    print("  Module 7 uses it to hand arrays to matplotlib.")

    # The sharing gotcha, demonstrated rather than described.
    t = torch.zeros(3)
    n = t.numpy()
    t[0] = 99.0
    print(f"\n  CAREFUL -- .numpy() SHARES memory, it does not copy:")
    print(f"    after setting tensor[0]=99, the numpy array is {n}")
    print("  Use .clone() first if you need an independent copy. (.cpu() does")
    print("  copy when the tensor is on a GPU, which is why you usually see")
    print("  .detach().cpu().numpy() as a single defensive idiom.)")

    print("\n" + "-" * 72)
    print("HANDOFF TO MODULE 4")
    print("-" * 72)
    print(f"  X_train {tuple(X_train.shape)} float32, y_train {tuple(y_train.shape)} int64.")
    print("  In Module 4 we replace the random W and b above with LEARNABLE")
    print("  parameters, and ask PyTorch to tell us which direction to move them.")


if __name__ == "__main__":
    main()
