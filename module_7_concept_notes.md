# Module 7 — Concept Notes: Visualisation and Reflection

> Code: `module_7_visualization.py` · Run: `uv run python module_7_visualization.py`
> Figures: `outputs/01`–`05`

---

## Why plot anything at all

Every number in this project has already been printed to a terminal. Nothing
in Module 7 is new information. What changes is **how fast you can read it**.

A 10×10 grid of integers is technically a confusion matrix. A heatmap is a
confusion matrix your visual system processes pre-attentively — you see the
dark diagonal and the pale off-diagonal smudges in well under a second,
without consciously reading a single number. That difference is the entire
argument for visualisation, and it is why "look at the loss curve" is the
first thing anyone says when your training goes wrong.

## The five figures

### 01 — Loss curves

The diagnostic plot of deep learning. You will draw this, or squint at
somebody else's, in essentially every project you ever do.

Three lines, three jobs: training loss (is it learning at all?), validation
loss (is it *generalising*?), and validation accuracy on a second axis.

The shape here is the textbook one. Both losses fall together until epoch
~15. Then training loss keeps sliding toward zero while validation loss flattens
and, after epoch 43, turns up. The shaded region to the right of the dashed
line is training that made the model *worse* at its actual job. Everything you
need to know about early stopping is in that picture.

Notice also that validation *accuracy* peaked around epoch 10, well before
validation *loss* bottomed out at 43. Loss and accuracy are different
questions — loss cares how confident you were, accuracy only cares whether the
argmax was right — and they disagree routinely. Watching both is why the plot
has two axes.

**Design notes:** a twin y-axis is normally a thing to avoid (two scales on one
plot invites misreading), but loss and accuracy over the same epochs is the
classic legitimate case. The annotation and the shaded span exist because a
reader should not have to infer the conclusion from the geometry — if the
figure has a point, say it on the figure.

### 02 — Confusion matrix heatmap

**Row-normalised**, which is the important choice. Raw counts mislead when
classes differ in size: 8 errors out of 1,000 and 8 out of 15 look identical
in a count heatmap. Dividing each row by its total makes every cell "what
fraction of this true class ended up here", which is comparable across rows.

The counts are still annotated in each cell. A heatmap shows the pattern; the
annotation lets you check the actual number without squinting at a colourbar.
Do both, always.

The text colour flips to white on dark cells. Without that the diagonal — the
most important cells — becomes unreadable. Small detail, and the difference
between a figure people use and one they skip past.

### 03 — Per-class precision and recall

Horizontal bars, because ten category names containing ampersands do not fit
under vertical bars without being rotated into illegibility. Choosing the
orientation your labels can survive is not a cosmetic decision.

Sorted by F1, so the struggling categories collect at one end and the reader's
eye finds the story without being told where to look. Sorting is the cheapest
way to make a bar chart mean something.

### 04 — Reliability diagram

Predicted confidence on x, observed accuracy on y, with the diagonal marking
perfect calibration. Bars below the line mean over-confidence; above means
under-confidence. `n=` labels on each bar because a bucket with 12 samples and
one with 63 deserve different amounts of your trust, and a bar chart hides
that by default.

### 05 — Token attribution: what the model actually learned

The most interesting figure, and the one with the neatest trick behind it.

A bag-of-words vector with a single 1 in position *i* is the document "just
token *i*, nothing else". Stack 588 of those and you have **the identity
matrix**. One forward pass over `torch.eye(588)` tells you what the model
thinks every individual token means, in the model's own units, with no
approximation and no attribution algorithm.

```python
logits = model(torch.eye(n_features))
centred = logits - logits.mean(dim=1, keepdim=True)
```

The centring matters: subtracting each row's mean measures "how much does this
token favour category *c* **relative to the others**" rather than picking up
the model's overall bias toward categories it sees more confidently.

Enjoy this while it lasts. It works because our input representation is
directly interpretable — one column is exactly one word. The moment you move
to embeddings and transformers, no column means anything on its own, and
interpretability becomes an entire research field (attention maps, integrated
gradients, probing classifiers, sparse autoencoders). Bag-of-words models are
transparent in a way modern ones simply are not, and that transparency is a
real, under-rated reason to try one first.

---

## The reflection: what the model learned, and where it struggles

### What it learned

**A vendor-to-category dictionary that nobody wrote down.** Nothing in this
codebase ever said "AWS means Cloud Software". The model inferred it from 60
passes over 620 examples, purely from co-occurrence between tokens and labels:

| Category | Tokens it learned to trust |
|---|---|
| Cloud Software | slack, openai, github, notion, twilio |
| Payroll | contractor, paychex, payroll, deel, gusto |
| Travel | expedia, amtrak, airbnb, marriott |
| Meals & Entertainment | zomato, grubhub, doordash, starbucks, chipotle |
| Professional Fees | mckinsey, deloitte, consulting, audit |
| Rent & Facilities | wework, regus, lease, janitorial |
| Bank Fees & Interest | charge, fee, interest, overdraft, stripe |

Two things in that table are worth stopping on.

**First, it learned category *concepts*, not just vendor names.** Bank Fees is
topped by `charge`, `fee`, and `interest` — generic English words, not
merchants. Rent & Facilities picked up `lease` and `janitorial`. The model
generalised from "these specific strings" to "words of this kind", which is
more than pure memorisation.

**Second, look at `overdr`, `doorda`, `airb`, `elec`, `lin`.** Those are
*fragments* — the debris of Module 1's truncated descriptions. The model
learned the broken pieces as separate features and correctly associated them
with the right categories. It routed around a data-quality problem without
being told the problem existed. Nobody designed that; it is what
frequency-based learning does when you give it broken data.

**And it learned what to ignore.** Reference numbers, city names, and
processor prefixes (`sq`, `paypal`, `ach`, `debit`) appear across all ten
categories at similar rates, so their weights stayed near zero. Not being
fooled by noise is a genuine thing the model learned, and it is invisible
unless you go looking for it.

### Where it struggles

84.0% on the test set, 24 errors, and the *composition* of those errors is the
finding:

- **12 IRREDUCIBLE (50%).** Shared vendors — `GOOGLE` (Cloud vs. Ads),
  `LINKEDIN` (Recruiter vs. ads), `SQUARE` (processing fees vs. the coffee),
  `APPLE` (MacBook vs. iCloud). The answer is not in the input. **No model
  fixes these** — not a bigger network, not a transformer, not a frontier LLM.
- **8 TRUNCATED (33%).** The feed cut off the vendor. The model is being asked
  to classify `"ACH DEBIT"`, a string that appears under every category. Its
  confidence collapses to ~0.46 on these, which is the correct response.
  Fixable in the ingestion pipeline, not here.
- **4 REAL (17%).** `AWS` and `FIGMA` misfiled despite being unambiguous. These
  are the only errors more data, more capacity, or better features would fix.

Compare figure 02 against Module 1's `AMBIGUOUS_VENDORS` table. The
off-diagonal cells sit almost exactly where that table said they would. **The
model rediscovered the structure of its own training data**, and the confusion
matrix reported it back to us without ever being told the structure existed.

That is the single most satisfying result in this project, and it is only
visible because we controlled the data generation. It is also a warning: on
real data you have no such table to compare against, and it is much harder to
know whether your errors are the model's fault or the data's.

### The 84% vs. 92% framing

```
Test accuracy             84.0%
Estimated ceiling         92.0%   (perfect on everything answerable)
Gap that is ours to close 12 transactions
```

"84% accuracy" is a number for a status update. "We are 12 transactions from
the best achievable, 8 of them are an ingestion bug, and here they are" is
something an engineer can act on. Always convert the first into the second.

### What this project does *not* show

Be as clear about the limits as the results:

- **Word order.** `"UBER EATS"` and `"EATS UBER"` are still the identical
  vector. Bag-of-words cannot represent sequence, full stop.
- **Unseen vendors.** A merchant absent from training produces a near-zero
  input and the model has nothing to work with. For a live merchant feed —
  where new vendors appear weekly — this is the *most* important limitation,
  and subword tokenisation (Module 2's notes) is the standard answer.
- **Scale.** 900 rows is a teaching dataset. Everything here is honest at this
  size; none of it is evidence about production behaviour.
- **Class imbalance.** Real ledgers are 60% one category. Our balanced data
  makes accuracy meaningful in a way it would not otherwise be.
- **Distribution shift.** Vendors change names, merge, and get re-branded. A
  model trained on last year's feed decays. Nothing here measures that.

### The honest summary

The model works, for a well-understood reason: **bag-of-words plus a
linear-ish classifier is genuinely a strong baseline for short,
keyword-driven text.** Transaction descriptions are close to the ideal case —
the category is usually determined by one token, order rarely matters, and the
vocabulary is small.

That is worth knowing as an engineering fact, not just a teaching convenience.
Reach for this before a transformer. It trains in four seconds on a CPU, it
has no serving infrastructure, and you can read its entire mind with an
identity matrix. Move to something bigger when you have measured that this
is not enough — and now you know how to measure it.

---

## Check your understanding

1. Why is the confusion-matrix heatmap row-normalised rather than showing raw
   counts? Give a concrete case where counts would mislead.
2. Validation accuracy peaked at epoch 10; validation loss bottomed at epoch
   43. Explain how both can be true.
3. `torch.eye(588)` gives the token attribution. Why does that work, and why
   will it stop working the moment you add an embedding layer?
4. The token `overdr` scores highly for Bank Fees. Where did that token come
   from, and what does its presence tell you about the data pipeline?
5. You want to raise accuracy from 84% to 90%. Which of the three error
   buckets should you work on, and what would you actually change?
6. The reliability diagram's first bucket has n=12. Why does that number
   matter when reading the bar above it?

---

## For Additional Learning

**Visualisation principles**

- Claus Wilke, *Fundamentals of Data Visualization* — free online at
  <https://clauswilke.com/dataviz/>. The best modern practical treatment;
  Chapters 4 (colour scales), 19 (avoiding common pitfalls) and 29 (telling a
  story) are most relevant here.
- Edward Tufte, *The Visual Display of Quantitative Information* (2nd ed.,
  2001). The source of "erase non-data ink", which is what `_style()` does.
- Tamara Munzner, *Visualization Analysis and Design* (2014) — the systematic
  treatment of which visual channel suits which kind of data.
- Cynthia Brewer's ColorBrewer — <https://colorbrewer2.org/>. Where sequential
  palettes like matplotlib's "Blues" come from, and how to pick one that
  survives greyscale printing and colour-blindness.

**Matplotlib**

- Matplotlib, *Quick start guide* —
  <https://matplotlib.org/stable/users/explain/quick_start.html>. Especially
  the Figure/Axes distinction, which is the thing most people never learn.
- Matplotlib, *Backends* —
  <https://matplotlib.org/stable/users/explain/figure/backends.html>, for why
  `matplotlib.use("Agg")` must come before importing pyplot.
- Nicolas Rougier, *Scientific Visualization: Python + Matplotlib* — free at
  <https://github.com/rougier/scientific-visualization-book>.

**Interpretability — where Figure 05 leads**

- Christoph Molnar, *Interpretable Machine Learning* — free at
  <https://christophm.github.io/interpretable-ml-book/>. The standard
  reference; the chapters on linear models explain why our identity-matrix
  trick is legitimate and where it stops being.
- Marco Ribeiro et al., *"Why Should I Trust You?": Explaining the Predictions
  of Any Classifier* (LIME, KDD 2016) — <https://arxiv.org/abs/1602.04938>
- Scott Lundberg & Su-In Lee, *A Unified Approach to Interpreting Model
  Predictions* (SHAP, NeurIPS 2017) — <https://arxiv.org/abs/1705.07874>
- Chris Olah et al., *Zoom In: An Introduction to Circuits* (Distill, 2020) —
  <https://distill.pub/2020/circuits/zoom-in/>. What interpretability turns
  into once models stop being transparent.

**Model reporting**

- Margaret Mitchell et al., *Model Cards for Model Reporting* (2018) —
  <https://arxiv.org/abs/1810.03993>. The "what this does not show" section
  above is an informal model card; this paper is the formal version.
- Timnit Gebru et al., *Datasheets for Datasets* —
  <https://arxiv.org/abs/1803.09010>. The same idea for Module 1's generator.
