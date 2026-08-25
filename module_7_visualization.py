"""
MODULE 7 -- Visualisation and reflection
========================================

CONCEPT THIS MODULE TEACHES: *seeing*. Every number this project produces has
already been printed to a terminal. None of it was easy to read. A 10x10 grid
of integers is technically the confusion matrix; a heatmap is the confusion
matrix in a form your visual cortex can process in half a second.

This module produces five figures and one interpretation:

  1. Loss curves          -- where training stopped helping (overfitting)
  2. Confusion heatmap    -- which category pairs the model conflates
  3. Per-class metrics    -- precision vs recall, side by side
  4. Reliability diagram  -- is the model's confidence trustworthy?
  5. Token attribution    -- WHAT DID THE MODEL ACTUALLY LEARN? We feed each
                             vocabulary token in on its own and read off which
                             category it argues for. This is the closest thing
                             to opening the model up and looking inside.

Run it:

    uv run python module_7_visualization.py

Outputs: five PNGs in outputs/.

Read module_7_concept_notes.md for the written reflection on what the model
learned, where it struggles, and what this whole project does and does not
prove.
"""

from __future__ import annotations

import json
from pathlib import Path

# THE ORDER OF THESE TWO LINES MATTERS.
#
# matplotlib defaults to an interactive backend that needs a display. On a
# server, in CI, or over SSH there is none, and importing pyplot either fails
# or hangs. "Agg" is the non-interactive backend: it renders straight to a
# file. Selecting it MUST happen before pyplot is imported.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import torch

from module_1_dataset import CATEGORIES
from module_3_tensors import get_tensors
from module_5_training_loop import ARTIFACT_DIR, load_model

OUTPUT_DIR = Path(__file__).parent / "outputs"

# One palette, used consistently across every figure. Defining it once (rather
# than letting each plot pick its own defaults) is what makes a set of figures
# look like it came from one person.
INK = "#1b2733"
TRAIN_COLOUR = "#2f6fb5"
VAL_COLOUR = "#d1603d"
ACCENT = "#3f8f6b"
GRID = "#dde3e8"


def _style(ax) -> None:
    """Apply the same restrained styling to every axes object.

    Removing the top and right spines and lightening the grid is the cheapest
    possible improvement to a matplotlib default plot: it deletes ink that
    carries no information, which is the whole of Tufte's argument.
    """
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8, alpha=0.7)
    ax.set_axisbelow(True)   # draw the grid BEHIND the data, never on top


# ---------------------------------------------------------------------------
# ARTIFACT LOADING
# ---------------------------------------------------------------------------

def load_artifacts() -> tuple[dict, dict]:
    """Read Module 5's training history and Module 6's evaluation results.

    If either is missing we run the earlier module rather than failing, so
    this script works standalone like every other module in the project.
    """
    history_path = ARTIFACT_DIR / "history.json"
    evaluation_path = ARTIFACT_DIR / "evaluation.json"

    if not history_path.exists():
        print("  No history.json -- running Module 5 to produce it...")
        from module_5_training_loop import save_artifacts, train_model
        model, history, _ = train_model(verbose=False)
        save_artifacts(model, history)

    if not evaluation_path.exists():
        print("  No evaluation.json -- running Module 6 to produce it...")
        import module_6_evaluation
        module_6_evaluation.main()

    with history_path.open() as fh:
        history = json.load(fh)
    with evaluation_path.open() as fh:
        evaluation = json.load(fh)

    return history, evaluation


# ---------------------------------------------------------------------------
# FIGURE 1 -- LOSS CURVES
# ---------------------------------------------------------------------------

def plot_loss_curves(history: dict) -> Path:
    """Training vs validation loss, with validation accuracy on a second axis.

    This is THE diagnostic plot of deep learning. You will draw it, or look at
    somebody else's version of it, in essentially every project you ever do.
    """
    epochs = history["epoch"]
    train_loss = history["train_loss"]
    val_loss = history["val_loss"]
    val_accuracy = history["val_accuracy"]

    figure, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    _style(ax)

    ax.plot(epochs, train_loss, color=TRAIN_COLOUR, linewidth=2, label="training loss")
    ax.plot(epochs, val_loss, color=VAL_COLOUR, linewidth=2, label="validation loss")

    # Mark the epoch where validation loss was lowest -- the early-stopping
    # point. Everything to the right of this line is training that made the
    # model worse on unseen data while making it better on seen data.
    best_index = int(np.argmin(val_loss))
    best_epoch = epochs[best_index]
    ax.axvline(best_epoch, color=INK, linestyle="--", linewidth=1, alpha=0.5)
    ax.annotate(
        f"lowest validation loss\n(epoch {best_epoch}) — stop here",
        xy=(best_epoch, val_loss[best_index]),
        xytext=(best_epoch * 0.55, max(val_loss) * 0.62),
        fontsize=9, color=INK,
        arrowprops=dict(arrowstyle="->", color=INK, alpha=0.6),
    )

    # Shade the overfitting region so the point is impossible to miss.
    ax.axvspan(best_epoch, epochs[-1], color=VAL_COLOUR, alpha=0.06)
    ax.text(best_epoch + (epochs[-1] - best_epoch) / 2, max(val_loss) * 0.9,
            "overfitting", ha="center", fontsize=9, color=VAL_COLOUR, alpha=0.9)

    ax.set_xlabel("epoch", color=INK)
    ax.set_ylabel("cross-entropy loss", color=INK)
    ax.legend(frameon=False, loc="upper right", fontsize=9)

    # A second y-axis sharing the same x. Use these sparingly -- two different
    # scales on one plot is easy to misread -- but loss and accuracy on the
    # same epochs is the classic legitimate case.
    ax2 = ax.twinx()
    ax2.plot(epochs, val_accuracy, color=ACCENT, linewidth=1.4,
             linestyle=":", label="validation accuracy")
    ax2.set_ylabel("validation accuracy", color=ACCENT)
    ax2.tick_params(axis="y", colors=ACCENT, labelsize=9)
    ax2.spines["top"].set_visible(False)
    ax2.set_ylim(0, 1)

    ax.set_title("Training vs validation loss: the model stops generalising "
                 "long before it stops learning",
                 fontsize=11, color=INK, pad=14, loc="left")

    path = OUTPUT_DIR / "01_loss_curves.png"
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    return path


# ---------------------------------------------------------------------------
# FIGURE 2 -- CONFUSION MATRIX HEATMAP
# ---------------------------------------------------------------------------

def plot_confusion_matrix(evaluation: dict) -> Path:
    """The confusion matrix as colour, row-normalised.

    ROW NORMALISATION is the important choice. Raw counts are misleading when
    classes have different sizes: 8 errors out of 1000 and 8 out of 15 look
    identical. Dividing each row by its total turns every cell into "what
    fraction of this true class went here", which is what you actually want to
    compare across rows.
    """
    matrix = np.array(evaluation["confusion_matrix"], dtype=float)
    # keepdims=True so the (10,1) row sums broadcast against the (10,10) matrix.
    normalised = matrix / matrix.sum(axis=1, keepdims=True)

    figure, ax = plt.subplots(figsize=(8.6, 7.4), dpi=150)

    image = ax.imshow(normalised, cmap="Blues", vmin=0, vmax=1)

    ax.set_xticks(range(len(CATEGORIES)))
    ax.set_yticks(range(len(CATEGORIES)))
    ax.set_xticklabels(CATEGORIES, rotation=45, ha="right", fontsize=8.5, color=INK)
    ax.set_yticklabels(CATEGORIES, fontsize=8.5, color=INK)
    ax.set_xlabel("PREDICTED category", color=INK, fontsize=10)
    ax.set_ylabel("TRUE category", color=INK, fontsize=10)

    # Write the raw count into every non-empty cell. A heatmap shows you the
    # pattern; the annotation lets you check the actual number without
    # squinting at a colourbar. Both, always.
    for i in range(len(CATEGORIES)):
        for j in range(len(CATEGORIES)):
            count = int(matrix[i, j])
            if count == 0:
                continue
            # White text on dark cells, dark text on light ones -- otherwise
            # the diagonal becomes unreadable.
            colour = "white" if normalised[i, j] > 0.55 else INK
            ax.text(j, i, str(count), ha="center", va="center",
                    fontsize=8.5, color=colour,
                    fontweight="bold" if i == j else "normal")

    colourbar = figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colourbar.set_label("fraction of the true class", color=INK, fontsize=9)
    colourbar.ax.tick_params(labelsize=8, colors=INK)

    # Two short lines rather than one long one: a single-line title on a
    # square figure runs off the right edge.
    ax.set_title("Confusion matrix\nThe dark diagonal is success; "
                 "the pale off-diagonal cells are the story",
                 fontsize=10.5, color=INK, pad=12, loc="left")

    path = OUTPUT_DIR / "02_confusion_matrix.png"
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    return path


# ---------------------------------------------------------------------------
# FIGURE 3 -- PER-CLASS PRECISION AND RECALL
# ---------------------------------------------------------------------------

def plot_per_class_metrics(evaluation: dict) -> Path:
    """Grouped horizontal bars: precision and recall for each category.

    Horizontal, because ten category names with ampersands do not fit under
    vertical bars without rotating them into illegibility. Choosing the
    orientation that fits your labels is not a cosmetic decision.
    """
    metrics = evaluation["per_class"]
    # Sort by F1 so the struggling categories collect at one end and the
    # reader's eye finds the story without being told where to look.
    metrics = sorted(metrics, key=lambda m: m["f1"])

    names = [m["category"] for m in metrics]
    precision = [m["precision"] for m in metrics]
    recall = [m["recall"] for m in metrics]

    y = np.arange(len(names))
    height = 0.38

    figure, ax = plt.subplots(figsize=(9, 6), dpi=150)
    _style(ax)
    ax.grid(axis="y", visible=False)   # horizontal gridlines only

    ax.barh(y + height / 2, precision, height, label="precision", color=TRAIN_COLOUR)
    ax.barh(y - height / 2, recall, height, label="recall", color=VAL_COLOUR)

    for i, (p, r) in enumerate(zip(precision, recall)):
        ax.text(p + 0.015, i + height / 2, f"{p:.2f}", va="center", fontsize=8, color=INK)
        ax.text(r + 0.015, i - height / 2, f"{r:.2f}", va="center", fontsize=8, color=INK)

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9, color=INK)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("score", color=INK)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.set_title("Precision vs recall by category: where the two diverge, "
                 "the failure mode differs",
                 fontsize=11, color=INK, pad=14, loc="left")

    path = OUTPUT_DIR / "03_per_class_metrics.png"
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    return path


# ---------------------------------------------------------------------------
# FIGURE 4 -- RELIABILITY DIAGRAM
# ---------------------------------------------------------------------------

def plot_calibration(evaluation: dict) -> Path:
    """Reliability diagram: predicted confidence vs observed accuracy.

    The diagonal is perfect calibration. Bars below it mean over-confidence
    (the model claims more certainty than it earns); bars above mean
    under-confidence.
    """
    buckets = [b for b in evaluation["calibration"] if b["count"] > 0]
    centres = [(b["low"] + min(b["high"], 1.0)) / 2 for b in buckets]
    accuracies = [b["accuracy"] for b in buckets]
    counts = [b["count"] for b in buckets]

    figure, ax = plt.subplots(figsize=(7.4, 5.6), dpi=150)
    _style(ax)

    ax.plot([0, 1], [0, 1], color=INK, linestyle="--", linewidth=1,
            alpha=0.5, label="perfect calibration")

    widths = [min(b["high"], 1.0) - b["low"] for b in buckets]
    ax.bar(centres, accuracies, width=[w * 0.85 for w in widths],
           color=TRAIN_COLOUR, alpha=0.85, label="observed accuracy")

    for centre, accuracy, count in zip(centres, accuracies, counts):
        ax.text(centre, accuracy + 0.03, f"n={count}", ha="center",
                fontsize=8, color=INK)

    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("model confidence", color=INK)
    ax.set_ylabel("observed accuracy", color=INK)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.set_title("Reliability diagram: bars near the dashed line mean the "
                 "confidence can be trusted",
                 fontsize=11, color=INK, pad=14, loc="left")

    path = OUTPUT_DIR / "04_calibration.png"
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    return path


# ---------------------------------------------------------------------------
# FIGURE 5 -- WHAT DID THE MODEL LEARN?
# ---------------------------------------------------------------------------

def token_attribution(top_k: int = 6):
    """Feed every vocabulary token in ALONE and see which category it argues for.

    THE TRICK: a bag-of-words vector with a single 1 in position i is the
    document "just token i, nothing else". Stack 588 of those and you have the
    identity matrix. One forward pass over it tells you what the model thinks
    each individual token means -- in the model's own units, with no
    approximation.

    This works because our input representation is directly interpretable
    (one column = one word). It is exactly what you CANNOT do once you move to
    embeddings and transformers, where interpretability becomes a research
    field of its own. Enjoy it while it lasts.
    """
    bundle = get_tensors()
    vocabulary = bundle["vocabulary"]
    index_to_token = {v: k for k, v in vocabulary.items()}
    n_features = len(vocabulary)

    model = load_model(n_features, len(CATEGORIES))
    if model is None:
        from module_5_training_loop import save_artifacts, train_model
        model, history, _ = train_model(verbose=False)
        save_artifacts(model, history)

    model.eval()
    with torch.no_grad():
        # torch.eye(n) is the n x n identity matrix: row i is one-hot at i.
        single_token_documents = torch.eye(n_features)
        logits = model(single_token_documents)      # (n_features, n_classes)

        # Subtract each row's mean so we measure "how much does this token
        # favour category c RELATIVE to the others", not the model's overall
        # bias toward popular categories.
        centred = logits - logits.mean(dim=1, keepdim=True)

    results = []
    for c, category in enumerate(CATEGORIES):
        scores = centred[:, c]
        best = torch.topk(scores, top_k)
        results.append({
            "category": category,
            "tokens": [index_to_token[i] for i in best.indices.tolist()],
            "scores": best.values.tolist(),
        })

    return results


def plot_token_attribution(attribution: list[dict]) -> Path:
    """A small-multiples grid: the tokens that most argue for each category."""
    figure, axes = plt.subplots(5, 2, figsize=(11, 12), dpi=150)

    for ax, entry in zip(axes.flatten(), attribution):
        _style(ax)
        ax.grid(axis="y", visible=False)

        # Reverse so the strongest token sits at the top of the bar chart.
        tokens = entry["tokens"][::-1]
        scores = entry["scores"][::-1]

        ax.barh(range(len(tokens)), scores, color=TRAIN_COLOUR, height=0.65)
        ax.set_yticks(range(len(tokens)))
        ax.set_yticklabels(tokens, fontsize=8.5, color=INK)
        ax.set_title(entry["category"], fontsize=9.5, color=INK, loc="left", pad=6)
        ax.tick_params(axis="x", labelsize=7.5)

    figure.suptitle(
        "What the model learned: the tokens that most argue for each category\n"
        "(each token fed in alone, logits centred per row)",
        fontsize=12, color=INK, x=0.02, ha="left", y=0.985,
    )

    path = OUTPUT_DIR / "05_token_attribution.png"
    # rect leaves room at the top for the two-line suptitle; without it
    # tight_layout would lay the subplots out as if the title were not there.
    figure.tight_layout(rect=(0, 0, 1, 0.955))
    figure.savefig(path)
    plt.close(figure)
    return path


# ---------------------------------------------------------------------------
# SCRIPT ENTRY POINT
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 72)
    print("MODULE 7: VISUALISATION AND REFLECTION")
    print("=" * 72)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLoading artifacts from Modules 5 and 6...")
    history, evaluation = load_artifacts()

    print("\n" + "-" * 72)
    print("DRAWING")
    print("-" * 72)

    paths = [
        plot_loss_curves(history),
        plot_confusion_matrix(evaluation),
        plot_per_class_metrics(evaluation),
        plot_calibration(evaluation),
    ]
    for path in paths:
        print(f"  wrote {path.relative_to(Path(__file__).parent)}")

    print("\n" + "-" * 72)
    print("WHAT DID THE MODEL ACTUALLY LEARN?")
    print("-" * 72)
    print("\n  Feeding each vocabulary token in on its own and reading which")
    print("  category it argues for. This is the model's learned dictionary.\n")

    attribution = token_attribution()
    for entry in attribution:
        tokens = ", ".join(entry["tokens"][:5])
        print(f"  {entry['category']:<26} {tokens}")

    path = plot_token_attribution(attribution)
    print(f"\n  wrote {path.relative_to(Path(__file__).parent)}")

    # ================= THE REFLECTION ======================================
    print("\n" + "-" * 72)
    print("REFLECTION -- read this next to the figures")
    print("-" * 72)

    best_epoch = history["epoch"][int(np.argmin(history["val_loss"]))]
    final_epoch = history["epoch"][-1]
    accuracy = evaluation["accuracy"]
    buckets = evaluation["error_buckets"]
    total_errors = sum(buckets.values())

    print(f"""
  WHAT IT LEARNED
    The token attribution above is a vendor-to-category dictionary that
    nobody wrote down. Nothing in the code said 'AWS means Cloud Software'.
    The model inferred it from {len(history['epoch'])} passes over 620 examples,
    purely from co-occurrence between tokens and labels.

    It also learned to IGNORE things. Reference numbers, city names and
    processor prefixes appear across all ten categories at similar rates, so
    their weights stayed near zero. Not being fooled by noise is a real
    thing the model learned, and it is invisible unless you go looking.

  WHERE IT STRUGGLES
    {accuracy:.1%} on the test set, {total_errors} errors:
      - {buckets.get('IRREDUCIBLE', 0):>2} IRREDUCIBLE -- shared vendors (GOOGLE, LINKEDIN, SQUARE).
           The answer is not in the input. Not fixable by any model.
      - {buckets.get('TRUNCATED', 0):>2} TRUNCATED   -- the feed cut off the vendor name.
           Fixable upstream, in the data pipeline, not here.
      - {buckets.get('REAL', 0):>2} REAL        -- the model had the information and missed.
           These are the only ones a better model would fix.

    Look at figure 02: the off-diagonal cells sit almost exactly where
    Module 1's AMBIGUOUS_VENDORS table said they would. The model
    rediscovered the structure of its own training data.

  WHAT THE TRAINING CURVE SAYS
    Validation loss bottomed out at epoch {best_epoch} and rose thereafter, while
    training loss kept falling to near zero. Epochs {best_epoch}-{final_epoch} made the model
    better at reciting the training set and worse at everything else.
    With 38,346 parameters and 620 training rows, that was always going
    to happen -- the model has enough capacity to memorise.

  WHAT THIS PROJECT DOES NOT SHOW
    - Word order. 'UBER EATS' and 'EATS UBER' are still the same vector.
    - Unseen vendors. A merchant absent from training produces a near-zero
      input, and the model has nothing to work with. Subword tokenisation
      (Module 2's notes) is the standard answer.
    - Scale. 900 rows is a teaching dataset. Everything here is honest at
      this size and none of it is evidence about production behaviour.

  THE HONEST SUMMARY
    The model works, for a well-understood reason: bag-of-words plus a
    linear-ish classifier is genuinely a strong baseline for short, keyword-
    driven text. That is worth knowing -- reach for this before a transformer,
    because it trains in four seconds on a CPU and you can read its mind with
    an identity matrix.
""")

    print("-" * 72)
    print("  Five figures in outputs/. Open them, then read")
    print("  module_7_concept_notes.md for the longer write-up.")
    print("-" * 72)


if __name__ == "__main__":
    main()
