# Module 2 — Concept Notes: Text → Numbers

> Code: `module_2_vectorization.py` · Run: `uv run python module_2_vectorization.py`

---

## The gap this module closes

A neural network is a pile of matrix multiplications. Matrix multiplication
consumes numbers. `"SQ *BLUE BOTTLE COFFEE #4471"` is not numbers.

Feature extraction is the bridge, and it has one hard requirement: **every
input must become a vector of the same fixed length**, regardless of how long
the original text was. A 3-word description and a 12-word description must
both come out as, say, 588 floats — because the first layer of the network is
a fixed-size weight matrix, and its shape cannot change per example.

## Bag-of-words, precisely

The construction is three steps.

**1. Tokenise.** Chop the string into atomic units. We chose "runs of letters
or digits, lower-cased":

```
"SQ *BLUE BOTTLE COFFEE #4471"  →  ["sq", "blue", "bottle", "coffee", "4471"]
```

**2. Build a vocabulary.** Collect every distinct token in the *training*
corpus, sort it, and assign each one an integer column index.

```
{"1000": 0, "ach": 1, ..., "azure": 315, ..., "zomato": 587}
```

This mapping *is* the feature space. It has 588 entries, so every vector will
have 588 slots forever after.

**3. Count.** For a document, slot *i* holds how many times vocabulary-token
*i* appeared.

$$x_i = \text{count of token } i \text{ in the document}$$

The name "bag of words" is literal: you tip the words into a bag and shake it.
What survives is *which* words and *how many*; what is lost is the order.

### The two properties that define it

- **Sparse.** A 5-token description in a 588-token vocabulary has 583 zeros —
  99.1% of the vector is empty. This is not a flaw; it is the structural
  signature of one-hot-derived text features, and it is why libraries store
  these matrices in compressed form.
- **Orthogonal.** Every token gets its own private dimension, at right angles
  to every other. `azure` is column 315 and `cloud` is column 337, and there is
  *nothing in the representation* connecting them. Their vectors have a dot
  product of exactly zero — the same as `azure` and `starbucks`. Bag-of-words
  believes all distinct words are equally unrelated.

## Two rules you must not break

### Fit on train, transform on everything

The vocabulary is learned from training data only. If you build it from the
full dataset, tokens that appear only in the test set get their own columns,
and knowledge of the test set has leaked into the model's architecture. Your
measured accuracy goes up and its meaning goes down.

scikit-learn encodes this rule in its API: `fit_transform()` on train,
`transform()` (never `fit_transform()`) on validation and test. Our
from-scratch version encodes it as a comment and a discipline, which is
exactly why the library API is the safer default in real projects — the rule
is enforced by the shape of the code rather than by your memory.

### Index 0 is a real column

```python
index = vocabulary.get(token)
if index is not None:      # NOT `if index:`
    vector[index] += 1.0
```

`if index:` would silently skip whichever token happens to sort first
alphabetically. This is the kind of bug that costs you an afternoon and half
a percent of accuracy, and you only find it by reading your own vectors.

## What TF-IDF adds, and what it doesn't

TF-IDF re-weights the counts:

$$\text{tfidf}(t, d) = \text{tf}(t, d) \times \log\frac{N}{\text{df}(t)}$$

where `tf` is the count in this document, `N` is the number of documents, and
`df(t)` is how many documents contain *t*. The effect: tokens appearing
everywhere (`debit`, `payment`, `inv`) get damped toward zero; rare tokens get
amplified.

Run the script and look at the highest-IDF tokens. They are Module 1's random
four-digit reference numbers. **IDF rewards rarity, and rarity is not
relevance.** TF-IDF is a useful, cheap heuristic — it is not a measure of
predictive value. Only the training signal can tell you which features matter,
which is what Module 4 and Module 5 are about. This project keeps raw counts
so that the weights you inspect in Module 4 have an unambiguous reading.

---

## From scratch vs. the library: the real tradeoff

Our 20-line `bag_of_words()` and scikit-learn's `CountVectorizer` produced
**numerically identical output** — the script asserts it on all 620 training
rows. So what are you paying for when you use the library?

### What `CountVectorizer` handles that our version does not

| Concern | Our version | `CountVectorizer` |
|---|---|---|
| **Memory** | Dense Python lists: ~2.8 MB for 620×588. Scales as rows × vocab. | `csr_matrix`: ~22 KB here, storing only the 2,759 non-zeros. At 1M docs × 100k vocab, dense is *terabytes*; sparse is fine. |
| **Speed** | Pure Python loop. | Cython/C inner loop. Modest gap at this size, orders of magnitude at scale. |
| **Unicode** | Our regex is `[a-z0-9]`, so `café`, `naïve`, `東京`, `₹` all silently lose characters. | `strip_accents`, proper Unicode-aware `\w` patterns. |
| **Vocabulary management** | We hold a dict and hope. | `min_df` / `max_df` / `max_features` / `stop_words`, plus `get_feature_names_out()` for inspection, and the whole thing is picklable as one object. |
| **N-grams** | Would require rewriting the tokeniser. | `ngram_range=(1,2)` — and note this is how you *partially* recover word order: bigrams make `"uber eats"` its own feature distinct from `"uber"` + `"eats"`. |
| **Fit/transform discipline** | A comment. | Enforced by the API; calling `transform` before `fit` raises. |
| **Serialisation** | You must save the vocab dict yourself, in a format that survives version changes. | One object, one `joblib.dump`. |
| **Correctness at the edges** | Empty documents, documents with only punctuation, duplicated tokens, encoding errors — all untested here. | Battle-tested against a decade of bug reports. |

### And what a Hugging Face tokenizer handles that *neither* does

The script measures it: **14.8% of test tokens are out-of-vocabulary** and are
silently dropped. Feed the model `"ANTHROPIC CLAUDE API SUBSCRIPTION"` — a
vendor it has never seen — and almost the entire input evaporates. The model
receives a near-zero vector and has literally nothing to classify.

Word-level vocabularies have no answer to this. Subword tokenisers (BPE,
WordPiece, SentencePiece — the tokenisers underneath BERT, GPT, and every
modern LLM) do:

```
"ANTHROPIC"  →  ["anth", "##ro", "##pic"]
```

An unseen word is decomposed into known fragments, so **nothing is ever
OOV**. A fixed 30k–50k subword vocabulary covers an unbounded space of words,
including typos, product codes, and vendors that did not exist last quarter.
For a transaction categoriser fed a live merchant feed, that is not a nicety —
new merchants appear every day.

Subword tokenisers also fix the orthogonality problem indirectly: because
`aws` and `azure` map into a shared embedding space (Module 3 onward), the
model can learn that they behave similarly. Bag-of-words structurally cannot.

### So when do you write it yourself?

**Write it from scratch when:**
- You are learning. Understanding beats convenience, and you cannot debug a
  black box you have never opened. (This is the entire reason for Part A.)
- Your tokenisation is genuinely domain-specific — accounting data has real
  cases here: preserving `#4521` as a reference-number marker, normalising
  currency amounts, keeping `AT&T` intact rather than splitting it into
  `at` + `t` (which our regex does; the script prints it).
- You need to ship inference somewhere the library will not run (an embedded
  device, a browser, a Postgres function).

**Use the library when:** basically every other time. It is faster, it handles
edge cases you have not thought of, it is what your colleagues will recognise,
and the maintenance burden is somebody else's. The scikit-learn version of
this module is six lines and has fewer bugs than the fifty lines above it.

The honest framing: writing it from scratch buys you *understanding*, which is
permanent. Using the library buys you *robustness and time*, which is what
production needs. You do the first once, per concept, and then you use the
second forever.

---

## Why this makes embeddings inevitable

Everything Module 2 exposes points the same direction:

1. Order is destroyed — `"UBER EATS"` and `"EATS UBER"` are the same vector.
2. Unseen words vanish — 14.8% of test tokens go to nowhere.
3. All tokens are mutually orthogonal — `aws` and `azure` are as unrelated as
   `aws` and `payroll`.
4. Dimensionality grows with vocabulary — 588 features from 900 tiny
   documents; a real merchant feed would give you hundreds of thousands.

An **embedding** replaces the one-column-per-word scheme with a dense learned
vector of, say, 128 dimensions per token, where similar tokens end up near
each other in that space. It fixes (3) and (4) directly, and it is the
foundation on which sequence models fix (1). Subword tokenisation fixes (2).

That whole progression — bag-of-words → embeddings → attention — is the
history of NLP in one line, and you have just built the first step by hand.

---

## Check your understanding

1. Why is the vocabulary built from `train` only? Name the specific failure
   mode if you use all the data.
2. Our tokeniser turns `AT&T` into `["at", "t"]`. Is that a bug? What would
   you have to change, and what would it cost you elsewhere?
3. `CountVectorizer`'s *default* `token_pattern` is `r"(?u)\b\w\w+\b"`. What
   does that do differently from ours, and why did the script have to override
   it to make the two implementations match?
4. The dense matrix is 2.8 MB and the sparse one is 22 KB. At what
   rows × vocabulary size does the dense representation stop being an option?
5. If you set `ngram_range=(1, 2)`, would `"UBER EATS"` and `"EATS UBER"` still
   produce identical vectors? Why?

---

## For Additional Learning

**Bag-of-words and TF-IDF, from first principles**

- Dan Jurafsky & James H. Martin, *Speech and Language Processing* (3rd ed.
  draft), Chapter 6, "Vector Semantics and Embeddings" — free at
  <https://web.stanford.edu/~jurafsky/slp3/>. §6.5 covers TF-IDF properly;
  Chapter 4 covers text classification with these features.
- Christopher Manning, Prabhakar Raghavan, Hinrich Schütze, *Introduction to
  Information Retrieval*, Chapter 6, "Scoring, term weighting and the vector
  space model" — free at <https://nlp.stanford.edu/IR-book/>.

**The scikit-learn side**

- scikit-learn User Guide, *Text feature extraction* —
  <https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction>
- scikit-learn tutorial, *Working With Text Data* —
  <https://scikit-learn.org/stable/tutorial/text_analytics/working_with_text_data.html>
- SciPy docs on *Sparse arrays* —
  <https://docs.scipy.org/doc/scipy/reference/sparse.html>, for why CSR is the
  right storage format here.

**Subword tokenisation (what fixes the OOV problem)**

- Rico Sennrich, Barry Haddow, Alexandra Birch, *Neural Machine Translation of
  Rare Words with Subword Units* (2016) — <https://arxiv.org/abs/1508.07909>.
  The paper that introduced BPE to NLP.
- Hugging Face NLP Course, Chapter 6, "The 🤗 Tokenizers library" —
  <https://huggingface.co/learn/nlp-course/chapter6/1>. Chapter 2 §4 is a
  shorter visual walkthrough of tokenisation.
- Taku Kudo & John Richardson, *SentencePiece* (2018) —
  <https://arxiv.org/abs/1808.06226>.
- Andrej Karpathy, *Let's build the GPT Tokenizer* (2024) —
  <https://www.youtube.com/watch?v=zduSFxRajkE>. Two hours, builds BPE from
  nothing; the natural sequel to Part A of this module.

**Where this is all heading (embeddings)**

- Tomas Mikolov et al., *Efficient Estimation of Word Representations in
  Vector Space* (2013) — <https://arxiv.org/abs/1301.3781> (word2vec).
- Chris Olah, *Deep Learning, NLP, and Representations* (2014) —
  <https://colah.github.io/posts/2014-07-NLP-RNNs-Representations/>. Still the
  clearest intuition for why dense representations beat one-hot.
