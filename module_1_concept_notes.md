# Module 1 — Concept Notes: The Dataset Comes First

> Code: `module_1_dataset.py` · Run: `uv run python module_1_dataset.py`

---

## The problem we are actually solving

An accounting product ingests a bank or card feed. Each row is roughly:

```
2025-07-14   SQ *BLUE BOTTLE COFFEE #4471   $18.40
```

and a bookkeeper has to decide which chart-of-accounts line it belongs to.
That decision is a **multi-class classification** problem: one input, and
exactly one correct label drawn from a fixed, finite set.

The word "fixed" is load-bearing. We are not asking the model to invent a
category. We are asking it to pick one of ten. Everything downstream — the
shape of the model's output layer, the loss function, the confusion matrix —
follows from that single design decision.

## Why *synthetic* data

Real transaction data is confidential, expensive to label, and impossible to
share. For learning it also has a subtler drawback: when a model performs
badly on real data you cannot tell whether the model is wrong or the labels
are. With synthetic data **you know the ground truth by construction** —
you wrote the generator. When Module 6 shows the model confusing Travel with
Meals & Entertainment, you can go read the generator and confirm that yes,
`UBER TRIP` and `UBER EATS` really do share a token, and the confusion is
the model correctly reflecting genuine ambiguity in the input rather than a
bug in your training loop.

Synthetic data is a *teaching* instrument here, not a production technique.
Real projects use it mainly to bootstrap before labelled data exists, or to
stress-test rare cases.

## The three ideas hiding in this module

### 1. A label taxonomy is a modelling decision, not a given

The ten categories in `CATEGORIES` are a design choice with consequences:

- **Granularity.** We could have used 3 categories (easier, less useful) or
  200 (a real chart of accounts, much harder, and many would have <5 examples).
- **Mutual exclusivity.** Our setup assumes exactly one correct answer. A
  client dinner while travelling is genuinely both Travel and Meals — real
  systems either pick a convention or move to *multi-label* classification,
  which changes the loss function (sigmoid + binary cross-entropy instead of
  softmax + cross-entropy, which is what we will use in Module 5).
- **Order.** `CATEGORIES` is an ordered list because Module 3 will convert a
  label to an integer by taking its index. `"Cloud Software"` *is* class 0 for
  the rest of this project. Reordering the list silently invalidates every
  saved model.

### 2. Reproducibility means "seeded", not "saved"

A pseudo-random number generator is a deterministic function. Given a starting
seed it emits the same sequence of numbers forever. So:

```python
rng = random.Random(42)
```

is what makes `generate_dataset()` a pure function of its seed. Two
consequences we lean on heavily:

- Every later module can just call `load_splits()` and get *the identical*
  data, with no file dependency and no requirement to run the modules in order.
- The `assert rows == again` at the bottom of `main()` is a real test. If
  someone later introduces a stray unseeded `random.choice()` or iterates over
  a `set` (whose order varies between runs), that assertion fires.

Note that we use a *separate* generator (`random.Random(seed + 1)`) for
splitting. Sharing one generator between generation and splitting would mean
that changing `n_per_category` also changes which rows land in the test set —
an invisible coupling that makes experiments hard to compare.

### 3. Train / validation / test, and why three

| Split | Who touches it | What it is for |
|---|---|---|
| **Train** (70%) | The optimiser | The model fits its weights on this and only this. |
| **Validation** (15%) | You, during development | Watch for overfitting; choose how long to train, how big the model is, what learning rate to use. |
| **Test** (15%) | Nobody, until the very end | One honest number at the end of Module 6. |

The reason for three rather than two is **information leakage through you**.
If you train, look at test accuracy, tweak the learning rate, and repeat, then
you — the human — have become an optimiser fitting to the test set. After ten
such rounds your test accuracy is no longer an estimate of unseen-data
performance; it is a number you selected for. The validation set exists to
absorb that tuning so the test set stays clean.

**Stratified** splitting means splitting each class separately and recombining,
so the class proportions are preserved in every split. With 150 test rows and
10 classes, a blind random split could easily leave a class with 8 rows or 22.
Per-class accuracy computed on 8 rows is almost pure noise.

### A note on class balance

Our dataset is perfectly balanced: 90 examples per category. Real accounting
data is not — a SaaS company might have 4,000 Cloud Software rows and 11 Bank
Fee rows. Balance is a deliberate simplification here because it makes one
thing true that is otherwise false: **accuracy is a meaningful metric**.

On a balanced 10-class problem, random guessing gets 10%, so 85% clearly means
something. On an imbalanced one where 60% of rows are Cloud Software, a model
that predicts "Cloud Software" for literally every input scores 60% and has
learned nothing. That is why Module 6 introduces the confusion matrix and
per-class metrics rather than stopping at a single accuracy number — those
tools are what you *must* use once balance goes away.

### The noise is the point

`_make_description()` wraps each vendor in processor junk: `SQ *`, `TST*`,
`POS DEBIT`, four-digit reference numbers, city names, random lower-casing.
None of that carries signal about the category. It is there so that:

- Module 2 has to decide what to do about case and punctuation.
- The model has to learn to ignore tokens like `4471` that appear across all
  ten categories with roughly equal frequency.

That second point is a real lesson: an uninformative token is not harmful in
itself. A well-trained linear model will simply learn a near-zero weight for
it. The danger is uninformative tokens that are *accidentally correlated* with
a class in the training set — with only 620 training rows, a reference number
that happens to appear twice under Payroll can pick up a spurious weight. That
is overfitting, and you will watch it happen in Module 5.

---

## Check your understanding

1. Why does `load_splits()` regenerate the data instead of reading the CSVs?
2. What would break if you inserted a new category in the *middle* of
   `CATEGORIES` after training a model?
3. If you set `N_PER_CATEGORY = 5`, what would happen to the test split, and
   why would test accuracy become untrustworthy?
4. Suppose you delete the validation split and tune the learning rate against
   the test set instead. Your final reported accuracy is 94%. In what direction
   is that number biased, and why?

---

## For Additional Learning

**On dataset design and the train/val/test discipline**

- Andrej Karpathy, *A Recipe for Training Neural Networks* —
  <https://karpathy.github.io/2019/04/25/recipe/>. The first section, "become
  one with the data", is exactly the habit this module is building.
- Google, *Machine Learning Crash Course: Training and Test Sets / Validation
  Set* — <https://developers.google.com/machine-learning/crash-course/overfitting/dividing-datasets>
- scikit-learn User Guide, *Cross-validation: evaluating estimator performance*
  — <https://scikit-learn.org/stable/modules/cross_validation.html>. Explains
  stratification and why a single held-out split is the simplest member of a
  larger family.
- Ian Goodfellow, Yoshua Bengio, Aaron Courville, *Deep Learning* (MIT Press,
  2016), Chapter 5 "Machine Learning Basics", §5.3 on hyperparameters and
  validation sets — free online at <https://www.deeplearningbook.org/>.

**On data quality and labels in practice**

- Cody Coleman et al. / the *Data-Centric AI* resources collected at
  <https://datacentricai.org/> — the argument that improving data beats
  improving models in most applied settings.
- Curtis Northcutt, Anish Athalye, Jonas Mueller, *Pervasive Label Errors in
  Test Sets Destabilize Machine Learning Benchmarks* (2021) —
  <https://arxiv.org/abs/2103.14749>. A good antidote to treating labels as
  ground truth.

**On class imbalance (what we deliberately avoided here)**

- scikit-learn, *Metrics and scoring* —
  <https://scikit-learn.org/stable/modules/model_evaluation.html>
- The `imbalanced-learn` documentation's introduction —
  <https://imbalanced-learn.org/stable/introduction.html>

**On reproducibility**

- PyTorch, *Reproducibility* notes —
  <https://pytorch.org/docs/stable/notes/randomness.html>. Relevant from
  Module 3 onwards, when a second source of randomness (weight initialisation)
  enters the picture.
