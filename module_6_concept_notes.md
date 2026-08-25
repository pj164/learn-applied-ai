# Module 6 — Concept Notes: Evaluation

> Code: `module_6_evaluation.py` · Run: `uv run python module_6_evaluation.py`

---

## Accuracy is where evaluation starts, not where it ends

Our model gets **84.0%** on the test set (126 of 150). On its own that number
is close to meaningless. Three questions turn it into information:

1. **Compared to what?** (baselines)
2. **Wrong *how*?** (the confusion matrix, per-class metrics)
3. **Whose fault?** (error analysis)

## 1. Baselines

| Baseline | Score | What it means |
|---|---|---|
| Random guessing | 10.0% | 1/C for C balanced classes |
| Always-majority-class | 10.0% | Our data is balanced, so this is no better |
| **Our model** | **84.0%** | |

On our balanced data these two baselines coincide, which is convenient but
hides the real lesson. **On imbalanced data — which real accounting data
emphatically is — the majority-class baseline can be 60% or higher.** A model
scoring 62% on such data has learned essentially nothing while looking
respectable in a status update.

Always compute the majority baseline. It takes one line and it has saved a lot
of people from shipping a constant function.

## 2. The confusion matrix

```
rows    = TRUE class      (what it actually was)
columns = PREDICTED class (what the model said)
```

`matrix[i][j]` = "how many class-*i* transactions were called class *j*". The
diagonal is correct; every off-diagonal cell names a *specific pair* the model
confuses, and in which direction.

Reading ours:

```
 3 x  TRUE Payroll                 -> PREDICTED Marketing & Advertising
 2 x  TRUE Bank Fees & Interest    -> PREDICTED Meals & Entertainment
 2 x  TRUE Cloud Software          -> PREDICTED Marketing & Advertising
```

Every one of these is a shared vendor from Module 1's `AMBIGUOUS_VENDORS`:
`LINKEDIN` (Recruiter seat vs. ads), `SQUARE` (card-reader fees vs. the coffee
bought through the terminal), `GOOGLE` (Cloud vs. Ads). **The confusion matrix
recovered the exact structure we built into the data**, without being told it
existed. That is what makes it the single most useful diagnostic in
classification: it turns "the model is 84% good" into a list of named,
investigable failure modes.

Note the asymmetry, too. Payroll → Marketing happens 3 times; Marketing →
Payroll happens 0 times. That is the model correctly learning that `LINKEDIN`
is *more often* Marketing, and paying for it on the minority rows. Rational
behaviour, not a bug.

## 3. Precision, recall, F1 — and why they differ

For class *c*, reading straight off the matrix:

| | Formula | The question it answers |
|---|---|---|
| **Precision** | TP / (TP + FP) | "When the model says *c*, how often is it right?" |
| **Recall** | TP / (TP + FN) | "Of all real *c*, how many did it find?" |
| **F1** | harmonic mean | A single number when you need one |

They trade off, and for a bookkeeping product they mean genuinely different
things:

- **Low precision on Marketing & Advertising (0.62)** — the model over-assigns
  this category. A bookkeeper reviewing the Marketing ledger finds it polluted
  with things that belong elsewhere.
- **Low recall on Cloud Software (0.53)** — nearly half of real Cloud Software
  transactions were filed somewhere else. The Cloud Software ledger is
  *understated*, which for a tax deduction is a material problem.

Same model, same accuracy, completely different remediation. This is why you
never report one aggregate number for a multi-class problem.

The **harmonic** mean (rather than arithmetic) is used for F1 because it
punishes imbalance: precision 1.0 with recall 0.0 gives F1 = 0, not 0.5. You
cannot game F1 by being excellent at one and useless at the other.

**Macro average** takes the unweighted mean across classes, so a class with 15
examples counts as much as one with 1,500. **Weighted average** weights by
support and will be dominated by your largest classes. On imbalanced data the
choice between them changes your headline number substantially; pick the one
that reflects what you actually care about, and say which you used.

## 4. Error analysis: the part most people skip

Section 4 of the script prints **every one of the 24 errors** with its true
label, predicted label, and the model's confidence. This is boring, manual,
and by a wide margin the highest-value activity in applied ML. Read your
errors.

Sorted into buckets:

| Bucket | Count | Share | Whose problem |
|---|---|---|---|
| **IRREDUCIBLE** | 12 | 50% | The data's. The answer is not in the input. |
| **TRUNCATED** | 8 | 33% | The pipeline's. Fix upstream ingestion. |
| **REAL** | 4 | 17% | The model's. More data/capacity/features would help. |

### Irreducible error (the Bayes error)

```
PAYMENT TO GOOGLE 7232      true: Cloud Software    predicted: Marketing    conf 0.95
sq *apple ref2235           true: Cloud Software    predicted: Office Sup   conf 0.92
```

`GOOGLE` is Google Cloud *and* Google Ads. `APPLE` is a MacBook *and* an
iCloud subscription. The statement line does not say which. **No model, at any
scale, fixes these** — not a bigger network, not a transformer, not GPT-5.
The information is absent.

This is the **Bayes error rate**: the irreducible floor imposed by the data
itself. Recognising when you have hit it is one of the most valuable skills in
applied ML, because the alternative is burning quarters trying to train your
way out of an information problem.

What *does* fix them is a better **product**, not a better model: use the
transaction amount ($4.99 vs $4,900 separates iCloud from a MacBook), the
vendor's history with this customer, or how this org coded the same merchant
last month. That is a feature-engineering and systems answer, and it only
becomes visible once you have classified your errors this way.

### Truncation error

```
ACH DEBIT       true: Travel                predicted: Utilities   conf 0.46
CHECKCARD       true: Rent & Facilities     predicted: Meals       conf 0.50
```

The feed cut the line before the vendor name. The model is being asked to
classify the string `"ACH DEBIT"`, which appears under every category. Note
that its confidence collapses to ~0.46 on these — **the model knows it does
not know**, which is exactly the behaviour you want. Fix: ingest the full
descriptor. No amount of training helps.

### Real error

```
ACH DEBIT AWS INV #9502     true: Cloud Software   predicted: Utilities   conf 0.33
ACH DEBIT FIGMA TORONTO ON  true: Cloud Software   predicted: Travel      conf 0.32
```

`AWS` and `FIGMA` are unambiguous vendors. The model had everything it needed
and got it wrong — probably because the training set contains few enough
examples of each that the noise tokens (`ach`, `debit`, `toronto`) picked up
spurious weight. Low confidence again, which is honest. **These 4 are the ones
more data or better features would actually fix.**

### The framing that matters

```
Test accuracy             : 84.0%
Estimated ceiling         : 92.0%   (perfect on everything answerable)
Gap that is ours to close : 12 transactions (8.0%)
```

"84% accuracy" is a number to report. "We are 12 transactions from the best
achievable, and here they are, and 8 of them are an ingestion bug" is
something an engineer can act on Monday morning.

## 5. Calibration: the number a product actually ships

Accuracy assumes you must answer every transaction. A real bookkeeping product
does not — it can auto-post the confident ones and route the rest to a human.
That makes **confidence** as important as correctness.

Our model:

| Confidence | Count | Actual accuracy |
|---|---|---|
| 0.00–0.50 | 12 | 8.3% |
| 0.50–0.70 | 13 | 53.8% |
| 0.70–0.90 | 27 | 85.2% |
| 0.90–0.99 | 63 | 95.2% |
| 0.99–1.01 | 35 | 100.0% |

Accuracy rises monotonically with confidence, and each bucket's accuracy is
close to its confidence range. Mean confidence 0.867 vs accuracy 0.840 — a
+0.027 over-confidence gap, which is mild.

**Do not assume this; measure it.** Modern neural networks trained to
convergence are typically *substantially* over-confident (Guo et al. 2017,
linked below) — they say 0.99 and are right 0.93 of the time — because
cross-entropy keeps rewarding higher confidence on training examples long
after the predictions stop changing. Our model got off lightly partly because
it is small.

The product decision this enables:

> Auto-post above 90% confidence → covers **65%** of transactions at **96.9%**
> accuracy; the remaining 35% go to a human queue.

**Shipping a model is choosing a threshold, not maximising accuracy.** Move the
threshold up and you get higher precision on less coverage; move it down and
you automate more at greater risk. That curve is the actual product decision,
and a single accuracy number cannot express it.

## From scratch vs. the library, again

The script builds the confusion matrix and all thirty precision/recall/F1
numbers in about 25 lines of plain Python, then asserts they match
`sklearn.metrics` exactly.

What sklearn adds: label handling for classes absent from a split, sample
weights, `zero_division` policy, normalisation options
(`normalize='true'|'pred'|'all'`), multilabel and multi-output support,
`classification_report` as a one-liner, and `ConfusionMatrixDisplay` for
plotting. None of it is conceptually beyond the 25 lines — all of it is
edge-case handling you would otherwise rediscover one bug at a time.

Write it once to know what the numbers are. Then use `classification_report`
forever.

---

## Check your understanding

1. `matrix[2][6] = 1`. Say in words what that means.
2. Cloud Software has precision 0.89 but recall 0.53. Describe, in terms of a
   bookkeeper's ledger, what is going wrong.
3. Why is F1 a *harmonic* mean rather than an arithmetic one?
4. Your model scores 94% on a dataset where 93% of rows are one class. What is
   the first thing you should check?
5. An error is bucketed IRREDUCIBLE. Name two changes that would *not* fix it
   and one that would.
6. You raise the auto-post threshold from 0.90 to 0.99. What happens to
   coverage, and what happens to the accuracy of what gets auto-posted?

---

## For Additional Learning

**Metrics and the confusion matrix**

- scikit-learn User Guide, *Metrics and scoring: quantifying the quality of
  predictions* —
  <https://scikit-learn.org/stable/modules/model_evaluation.html>
- Google, *Machine Learning Crash Course: Classification* —
  <https://developers.google.com/machine-learning/crash-course/classification/accuracy-precision-recall>
- Jason Brownlee, *Tour of Evaluation Metrics for Imbalanced Classification* —
  <https://machinelearningmastery.com/tour-of-evaluation-metrics-for-imbalanced-classification/>
- David Powers, *Evaluation: From Precision, Recall and F-Measure to ROC,
  Informedness, Markedness & Correlation* (2011) —
  <https://arxiv.org/abs/2010.16061>. A thorough critique of F1 and why the
  metric you pick encodes an opinion.

**Error analysis as a practice**

- Andrew Ng, *Machine Learning Yearning* — free at
  <https://info.deeplearning.ai/machine-learning-yearning-book>. Chapters
  13–19 are the definitive treatment of manual error analysis and of
  distinguishing avoidable bias from irreducible error.
- Andrej Karpathy, *A Recipe for Training Neural Networks* —
  <https://karpathy.github.io/2019/04/25/recipe/>, on inspecting predictions
  rather than trusting aggregate metrics.
- Marco Tulio Ribeiro et al., *Beyond Accuracy: Behavioral Testing of NLP
  Models with CheckList* (ACL 2020) — <https://arxiv.org/abs/2005.04118>.
  Treating model evaluation like software testing.

**Bayes error and irreducible uncertainty**

- Goodfellow, Bengio & Courville, *Deep Learning*, §5.2 on capacity,
  overfitting and the Bayes error — <https://www.deeplearningbook.org/>
- Northcutt, Athalye & Mueller, *Pervasive Label Errors in Test Sets* —
  <https://arxiv.org/abs/2103.14749>. What happens when your "irreducible"
  error is actually wrong labels.

**Calibration**

- Chuan Guo, Geoff Pleiss, Yu Sun, Kilian Weinberger, *On Calibration of
  Modern Neural Networks* (ICML 2017) — <https://arxiv.org/abs/1706.04599>.
  The paper that documented modern networks' over-confidence and introduced
  temperature scaling as the fix. Directly relevant to Section 6.
- scikit-learn, *Probability calibration* —
  <https://scikit-learn.org/stable/modules/calibration.html>
- Google, *Classification: Thresholding* —
  <https://developers.google.com/machine-learning/crash-course/classification/thresholding>
