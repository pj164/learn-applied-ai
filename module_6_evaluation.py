"""
MODULE 6 -- Evaluation: not "is it good?" but "where and why does it fail?"
===========================================================================

CONCEPT THIS MODULE TEACHES: *evaluation*. A single accuracy number is the
least interesting thing you can learn about a classifier. This module spends
the test set -- once -- and then interrogates the result:

  1. Baselines, so accuracy means something.
  2. The confusion matrix, built by hand and then with scikit-learn.
  3. Per-class precision, recall and F1, by hand and then with scikit-learn.
  4. Every single misclassified transaction, printed with the model's
     confidence, and sorted into three buckets:
        - IRREDUCIBLE: the input genuinely does not contain the answer
        - TRUNCATED:   the bank feed cut off the informative token
        - REAL:        the model should have got this one and did not
  5. Confidence calibration: when the model says 95%, is it right 95% of
     the time? (This is the number an accounting product would actually
     productise: auto-post the confident ones, queue the rest for a human.)

Run it:

    uv run python module_6_evaluation.py

Outputs: artifacts/evaluation.json, consumed by Module 7.

Read module_6_concept_notes.md for the theory.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from module_1_dataset import AMBIGUOUS_VENDORS, CATEGORIES, VENDORS_CONTAINING
from module_3_tensors import get_tensors
from module_5_training_loop import ARTIFACT_DIR, load_model, save_artifacts, train_model


# ---------------------------------------------------------------------------
# METRICS, FROM SCRATCH
# ---------------------------------------------------------------------------

def confusion_matrix_from_scratch(y_true: torch.Tensor, y_pred: torch.Tensor,
                                  n_classes: int) -> list[list[int]]:
    """Count how often true class i was predicted as class j.

    The convention -- and it is worth burning in, because getting it backwards
    inverts every conclusion you draw:

        ROWS    = the TRUE class (what it actually was)
        COLUMNS = the PREDICTED class (what the model said)

    So matrix[i][j] = "how many class-i transactions were called class j".
    The diagonal (i == j) is correct predictions. Everything off-diagonal is
    an error, and WHERE it sits tells you which pair of categories the model
    cannot tell apart.
    """
    # A 10x10 grid of zeros. Note the list comprehension: writing
    # [[0]*n]*n would create n references to the SAME row, and every write
    # would appear to hit all rows at once. A classic Python trap.
    matrix = [[0 for _ in range(n_classes)] for _ in range(n_classes)]

    for true, predicted in zip(y_true.tolist(), y_pred.tolist()):
        matrix[true][predicted] += 1

    return matrix


def per_class_metrics_from_scratch(matrix: list[list[int]]) -> list[dict]:
    """Compute precision, recall and F1 for each class from the matrix alone.

    For class c, reading off the confusion matrix:

        TP (true positives)  = matrix[c][c]              -- called c, and was c
        FP (false positives) = sum(matrix[i][c]) - TP    -- called c, wasn't c
        FN (false negatives) = sum(matrix[c][i]) - TP    -- was c, called other

        precision = TP / (TP + FP)   "when it says c, how often is it right?"
        recall    = TP / (TP + FN)   "of all real c, how many did it find?"
        F1        = harmonic mean of the two

    Precision and recall answer DIFFERENT questions and trade off against each
    other. For a bookkeeping product they mean concrete, different things --
    see the concept notes.
    """
    n = len(matrix)
    results = []

    for c in range(n):
        tp = matrix[c][c]
        fp = sum(matrix[i][c] for i in range(n)) - tp   # column sum minus diagonal
        fn = sum(matrix[c][i] for i in range(n)) - tp   # row sum minus diagonal
        support = tp + fn                               # how many real class-c examples exist

        # Guard against division by zero: a class the model never predicts has
        # no precision defined. Convention (and sklearn's default) is to
        # report 0.0 and warn.
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)

        results.append({
            "category": CATEGORIES[c], "precision": precision,
            "recall": recall, "f1": f1, "support": support,
        })

    return results


# ---------------------------------------------------------------------------
# ERROR CLASSIFICATION
# ---------------------------------------------------------------------------

def ambiguous_vendor_in(description: str) -> str | None:
    """Return the ambiguous vendor this description uses, if any.

    Care is needed: "AMAZON WEB SERVICES" contains the substring "AMAZON" but
    is NOT ambiguous -- the extra tokens fully disambiguate it. So we first
    reject any description containing an unambiguous superset string.
    """
    upper = description.upper()

    for vendor in AMBIGUOUS_VENDORS:
        if vendor not in upper:
            continue
        # Is this actually one of the unambiguous vendors that happens to
        # contain the ambiguous string?
        supersets = VENDORS_CONTAINING.get(vendor, [])
        if any(superset in upper for superset in supersets):
            continue
        return vendor

    return None


def looks_truncated(description: str) -> bool:
    """Heuristic: Module 1 truncates to 9-16 characters, mid-word.

    This is a heuristic and it will occasionally misfire on a naturally short
    description. We use it for triage, not for accounting.
    """
    return len(description) <= 16


# ---------------------------------------------------------------------------
# SCRIPT ENTRY POINT
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 72)
    print("MODULE 6: EVALUATION")
    print("=" * 72)

    bundle = get_tensors()
    X_test, y_test, test_rows = bundle["test"]
    n_features, n_classes = X_test.shape[1], len(CATEGORIES)

    # ================= 0. GET A MODEL ======================================
    model = load_model(n_features, n_classes)
    if model is None:
        print("\nNo saved model found -- training one (run Module 5 first to skip this).")
        model, history, bundle = train_model(verbose=False)
        save_artifacts(model, history)
        X_test, y_test, test_rows = bundle["test"]
    else:
        print(f"\nLoaded trained weights from {ARTIFACT_DIR / 'model.pt'}")

    # THE MOMENT WE SPEND THE TEST SET.
    #
    # Everything up to here was chosen using the training and validation
    # splits. This is the first and only time the test data touches the model.
    # Every time you look at this number and then go change something, you
    # burn a little of its honesty (see Module 1's notes on leakage-through-you).
    model.eval()
    with torch.no_grad():
        logits = model(X_test)
        probabilities = F.softmax(logits, dim=1)
        predictions = logits.argmax(dim=1)
        confidence = probabilities.max(dim=1).values

    correct = (predictions == y_test)
    accuracy = correct.float().mean().item()

    # ================= 1. BASELINES ========================================
    print("\n" + "-" * 72)
    print("1. BASELINES -- what does this accuracy have to beat?")
    print("-" * 72)

    random_baseline = 1.0 / n_classes
    # "Majority class" baseline: always answer whichever class is commonest.
    majority = y_test.bincount().max().item() / len(y_test)

    print(f"  random guessing        : {random_baseline:>6.1%}")
    print(f"  always-majority-class  : {majority:>6.1%}   (our data is balanced,")
    print(f"                                    so this is barely above random)")
    print(f"  OUR MODEL              : {accuracy:>6.1%}   ({int(correct.sum())}/{len(y_test)} correct)")
    print("\n  A number without a baseline is not a result. On an IMBALANCED")
    print("  dataset -- which real accounting data very much is -- the")
    print("  always-majority baseline can be 60%+, and a model scoring 62%")
    print("  has learned essentially nothing while looking respectable.")

    # ================= 2. CONFUSION MATRIX =================================
    print("\n" + "-" * 72)
    print("2. THE CONFUSION MATRIX -- rows = TRUE, columns = PREDICTED")
    print("-" * 72)

    matrix = confusion_matrix_from_scratch(y_test, predictions, n_classes)

    # Print it with short labels so 10 columns fit in a terminal.
    short = [c[:9] for c in CATEGORIES]
    header = "".join(f"{i:>5}" for i in range(n_classes))
    corner = "true \\ pred"
    print(f"\n  {corner:<26}{header}   total")
    for i, category in enumerate(CATEGORIES):
        row = "".join(
            # Mark the diagonal so correct counts are visually distinct.
            f"{matrix[i][j]:>5}" if i != j else f"{matrix[i][j]:>4}*"
            for j in range(n_classes)
        )
        print(f"  {i}. {category:<23}{row}   {sum(matrix[i]):>5}")
    print(f"\n  (* = the diagonal: correct predictions. Column index j maps to")
    print(f"   the category numbered j in the row labels above.)")

    # --- The library version, and a check ---------------------------------
    from sklearn.metrics import confusion_matrix as sk_confusion_matrix

    sk_matrix = sk_confusion_matrix(y_test.numpy(), predictions.numpy(),
                                    labels=list(range(n_classes)))
    assert sk_matrix.tolist() == matrix, "our matrix disagrees with sklearn!"
    print("\n  sklearn.metrics.confusion_matrix agrees with ours exactly.")
    print("  (Same 6 lines of counting; sklearn adds label handling, sample")
    print("   weights, normalisation options and a plotting helper.)")

    # --- Read the off-diagonal --------------------------------------------
    print("\n  The biggest confusions (off-diagonal cells, largest first):")
    confusions = [
        (matrix[i][j], i, j)
        for i in range(n_classes) for j in range(n_classes)
        if i != j and matrix[i][j] > 0
    ]
    confusions.sort(reverse=True)
    for count, i, j in confusions[:8]:
        print(f"    {count:>2} x  TRUE {CATEGORIES[i]:<24} -> PREDICTED {CATEGORIES[j]}")

    # ================= 3. PER-CLASS METRICS ================================
    print("\n" + "-" * 72)
    print("3. PER-CLASS PRECISION / RECALL / F1")
    print("-" * 72)

    metrics = per_class_metrics_from_scratch(matrix)

    print(f"\n  {'category':<26}{'precision':>10}{'recall':>9}{'f1':>8}{'support':>9}")
    for m in metrics:
        print(f"  {m['category']:<26}{m['precision']:>10.2f}{m['recall']:>9.2f}"
              f"{m['f1']:>8.2f}{m['support']:>9}")

    # Macro average: the unweighted mean across classes. It treats a class
    # with 15 examples exactly as importantly as one with 1,500 -- which is
    # usually what you want when small classes matter.
    macro_f1 = sum(m["f1"] for m in metrics) / len(metrics)
    print(f"  {'MACRO AVERAGE':<26}{'':>10}{'':>9}{macro_f1:>8.2f}{len(y_test):>9}")

    # --- The library version, and a check ---------------------------------
    from sklearn.metrics import classification_report, precision_recall_fscore_support

    sk_p, sk_r, sk_f1, sk_support = precision_recall_fscore_support(
        y_test.numpy(), predictions.numpy(),
        labels=list(range(n_classes)), zero_division=0,
    )
    for i, m in enumerate(metrics):
        assert abs(m["precision"] - sk_p[i]) < 1e-9
        assert abs(m["recall"] - sk_r[i]) < 1e-9
        assert abs(m["f1"] - sk_f1[i]) < 1e-9
    print("\n  sklearn's precision_recall_fscore_support agrees with ours on all")
    print("  30 numbers. classification_report() prints the same table in one line:")
    print()
    report = classification_report(y_test.numpy(), predictions.numpy(),
                                   labels=list(range(n_classes)),
                                   target_names=CATEGORIES, zero_division=0)
    print("    " + report.replace("\n", "\n    "))

    # ================= 4. EVERY ERROR, INSPECTED ===========================
    print("-" * 72)
    print("4. EVERY MISCLASSIFIED TRANSACTION")
    print("-" * 72)

    wrong_indices = (~correct).nonzero(as_tuple=True)[0].tolist()

    buckets = {"IRREDUCIBLE": [], "TRUNCATED": [], "REAL": []}

    print(f"\n  {len(wrong_indices)} errors out of {len(y_test)} test transactions.\n")
    print(f"  {'description':<40}{'true':<18}{'predicted':<18}{'conf':>6}  bucket")
    print("  " + "-" * 88)

    for idx in wrong_indices:
        row = test_rows[idx]
        true_name = CATEGORIES[y_test[idx].item()]
        pred_name = CATEGORIES[predictions[idx].item()]
        conf = confidence[idx].item()

        # Triage: was this error the model's fault, or the data's?
        vendor = ambiguous_vendor_in(row.description)
        if vendor is not None:
            bucket = "IRREDUCIBLE"
            note = f"IRREDUCIBLE ({vendor})"
        elif looks_truncated(row.description):
            bucket = "TRUNCATED"
            note = "TRUNCATED"
        else:
            bucket = "REAL"
            note = "REAL"

        buckets[bucket].append({
            "description": row.description, "true": true_name,
            "predicted": pred_name, "confidence": conf,
        })

        text = row.description if len(row.description) <= 38 else row.description[:35] + "..."
        print(f"  {text:<40}{true_name[:16]:<18}{pred_name[:16]:<18}{conf:>6.2f}  {note}")

    # ================= 5. WHERE THE ERRORS COME FROM =======================
    print("\n" + "-" * 72)
    print("5. WHOSE FAULT ARE THE ERRORS?")
    print("-" * 72)

    n_wrong = len(wrong_indices)
    print(f"\n  Of {n_wrong} errors:")
    for name, items in buckets.items():
        share = 100 * len(items) / n_wrong if n_wrong else 0
        print(f"    {name:<13} {len(items):>3}  ({share:>4.1f}%)")

    print("\n  IRREDUCIBLE: the description uses a vendor that genuinely belongs to")
    print("    more than one category ('AMAZON' = office chairs or EC2). The answer")
    print("    is not in the input. No model, however large, fixes these. A better")
    print("    PRODUCT does -- by using the amount, the vendor's history with this")
    print("    customer, or how this org coded the same merchant last month.")
    print("  TRUNCATED: the feed cut off the informative token. Fixed upstream, by")
    print("    ingesting the full descriptor, not by more training.")
    print("  REAL: the model had enough information and still got it wrong. THESE")
    print("    are the ones more data, more capacity, or better features would fix.")

    # How close are we to the theoretical ceiling?
    reducible = len(buckets["REAL"]) + len(buckets["TRUNCATED"])
    ceiling = 1 - (len(buckets["IRREDUCIBLE"]) / len(y_test))
    print(f"\n  Test accuracy            : {accuracy:.1%}")
    print(f"  Estimated ceiling         : {ceiling:.1%}  "
          f"(perfect on everything answerable)")
    print(f"  Gap that is ours to close : {reducible} transactions "
          f"({100 * reducible / len(y_test):.1f}%)")
    print("\n  THIS is the useful framing. '90% accuracy' says nothing on its own.")
    print("  'We are N transactions away from the best achievable, and here they")
    print("  are' is something an engineer can act on.")

    # ================= 6. CONFIDENCE CALIBRATION ===========================
    print("\n" + "-" * 72)
    print("6. CALIBRATION -- can we trust the model's confidence?")
    print("-" * 72)
    print("\n  Bucket predictions by how confident the model was, then check how")
    print("  often it was actually right in each bucket.\n")
    print(f"  {'confidence':<16}{'count':>7}{'accuracy':>11}")

    edges = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 0.99), (0.99, 1.01)]
    calibration = []
    for low, high in edges:
        mask = (confidence >= low) & (confidence < high)
        count = int(mask.sum())
        if count == 0:
            print(f"  {f'{low:.2f}-{high:.2f}':<16}{0:>7}{'-':>11}")
            calibration.append({"low": low, "high": high, "count": 0, "accuracy": None})
            continue
        bucket_accuracy = correct[mask].float().mean().item()
        print(f"  {f'{low:.2f}-{high:.2f}':<16}{count:>7}{bucket_accuracy:>10.1%}")
        calibration.append({"low": low, "high": high, "count": count,
                            "accuracy": bucket_accuracy})

    # Rather than asserting a general claim, measure this model. Mean
    # confidence minus actual accuracy is the standard summary: positive means
    # over-confident, negative means under-confident, ~0 means calibrated.
    mean_confidence = confidence.mean().item()
    gap = mean_confidence - accuracy
    print("\n  A WELL-CALIBRATED model's accuracy in each row roughly matches that")
    print("  row's confidence range. Measuring ours rather than assuming:")
    print(f"    mean confidence  = {mean_confidence:.3f}")
    print(f"    actual accuracy  = {accuracy:.3f}")
    print(f"    difference       = {gap:+.3f}  "
          f"({'over-confident' if gap > 0.02 else 'under-confident' if gap < -0.02 else 'well calibrated'})")
    if gap > 0.02:
        print("  Over-confident, which is the usual outcome: cross-entropy keeps")
        print("  rewarding higher confidence on training examples long after the")
        print("  predictions themselves stop changing, so a model trained to")
        print("  convergence tends to overstate how sure it is.")
    else:
        print("  This model is close to calibrated, which is a slightly lucky")
        print("  result rather than something we engineered. Larger networks")
        print("  trained to convergence are usually noticeably over-confident --")
        print("  see Guo et al. 2017 in the concept notes. Do not assume good")
        print("  calibration; measure it, as we just did.")

    # The product decision this enables.
    threshold = 0.9
    auto = confidence >= threshold
    if int(auto.sum()) > 0:
        auto_accuracy = correct[auto].float().mean().item()
        coverage = auto.float().mean().item()
        print(f"\n  The decision this actually enables, for a bookkeeping product:")
        print(f"    auto-post everything above {threshold:.0%} confidence")
        print(f"      -> covers {coverage:.0%} of transactions at {auto_accuracy:.1%} accuracy")
        print(f"      -> the remaining {1-coverage:.0%} go to a human queue")
        print("    Shipping a model is choosing a threshold, not maximising accuracy.")

    # ================= 7. SAVE FOR MODULE 7 ================================
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "accuracy": accuracy,
        "confusion_matrix": matrix,
        "categories": CATEGORIES,
        "per_class": metrics,
        "macro_f1": macro_f1,
        "error_buckets": {k: len(v) for k, v in buckets.items()},
        "errors": [e for items in buckets.values() for e in items],
        "calibration": calibration,
        "confidence": confidence.tolist(),
        "correct": correct.tolist(),
    }
    with (ARTIFACT_DIR / "evaluation.json").open("w") as fh:
        json.dump(payload, fh, indent=2)

    print("\n" + "-" * 72)
    print("HANDOFF TO MODULE 7")
    print("-" * 72)
    print(f"  Wrote {ARTIFACT_DIR / 'evaluation.json'}")
    print("  Module 7 draws the loss curves and the confusion-matrix heatmap,")
    print("  because a 10x10 grid of numbers is much easier to read as colour.")


if __name__ == "__main__":
    main()
