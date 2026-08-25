"""
MODULE 2 -- Turning text into numbers, twice
============================================

CONCEPT THIS MODULE TEACHES: *feature extraction*. A neural network cannot
consume the string "SQ *BLUE BOTTLE COFFEE #4471". It consumes a fixed-length
vector of floats. This module is entirely about the bridge between those two
worlds, and it builds that bridge TWICE:

  PART A -- from scratch, in plain Python, with no libraries. You will write
            the tokeniser, the vocabulary, and the bag-of-words vector by hand
            so that nothing about the representation is mysterious.

  PART B -- the same thing using scikit-learn's CountVectorizer, plus
            TfidfVectorizer as a preview of weighting. We then assert that the
            two produce *numerically identical* output, which is the strongest
            possible proof that you now understand what the library does.

  PART C -- the limits of bag-of-words: word order is destroyed, unseen words
            vanish, and the vector has no notion that "AWS" and "AMAZON WEB
            SERVICES" are related. This is the motivation for embeddings and
            subword tokenisers later.

Run it:

    uv run python module_2_vectorization.py

Read module_2_concept_notes.md for the theory and the library-vs-scratch
tradeoff discussion.
"""

from __future__ import annotations

from collections import Counter
import re
import time

# Module 1 is imported, not re-implemented. Because generation is seeded, this
# gives us exactly the same dataset every time with no file dependency.
from module_1_dataset import CATEGORIES, Transaction, load_splits


# ---------------------------------------------------------------------------
# PART A -- FROM SCRATCH
# ---------------------------------------------------------------------------

# A "token" is whatever we decide the atomic unit of text is. Here: any run of
# letters or digits. Everything else (spaces, *, #, -, .) is a separator and is
# thrown away.
#
# This one regex encodes several decisions that a library would make silently:
#   - punctuation is a separator, not a token
#   - "#4471" becomes the token "4471" (the # is dropped)
#   - "AT&T" becomes TWO tokens, "at" and "t" -- arguably wrong! Look at the
#     output and see for yourself. This is a real, visible consequence of a
#     one-line design choice, which is exactly why we are doing it by hand.
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Split a raw statement description into a list of lowercase tokens.

    Two steps, and both are choices you could make differently:

    1. Lower-case everything. Module 1 randomly lower-cased ~20% of the data,
       so without this step "STARBUCKS" and "starbucks" would be two unrelated
       features and we would be splitting our evidence in half.
    2. Extract runs of [a-z0-9]. After lower-casing, [a-z] covers all letters.
    """
    return TOKEN_PATTERN.findall(text.lower())


def build_vocabulary(documents: list[str], min_count: int = 1) -> dict[str, int]:
    """Build the mapping {token -> column index} that defines our feature space.

    THE CRITICAL RULE: the vocabulary is built from the TRAINING SET ONLY.

    If we built it from all the data, tokens that only appear in the test set
    would get their own columns, and information about the test set would have
    leaked into the model's design. That inflates your measured accuracy and is
    one of the most common silent mistakes in applied ML.

    `min_count` drops tokens that appear fewer than N times. A token seen once
    in 620 documents cannot support a reliable weight -- the model would just
    memorise that one example. Raising min_count is therefore a form of
    regularisation as well as a way to shrink the model.
    """
    # Count how many times each token occurs across the whole training corpus.
    counts: Counter[str] = Counter()
    for doc in documents:
        counts.update(tokenize(doc))

    # Keep only sufficiently frequent tokens, and sort them alphabetically.
    #
    # Why sort? Two reasons. (1) Determinism: dict/set iteration order must
    # never decide our column layout. (2) It happens to be exactly what
    # scikit-learn does, which lets Part B compare like with like.
    kept = sorted(token for token, n in counts.items() if n >= min_count)

    # The vocabulary IS the feature space: token -> which column of the vector.
    return {token: index for index, token in enumerate(kept)}


def bag_of_words(text: str, vocabulary: dict[str, int]) -> list[float]:
    """Convert one document into a fixed-length count vector.

    The output has one slot per vocabulary entry. Slot i holds the number of
    times vocabulary-token i appeared in this document. Almost every slot is
    zero -- a 6-token description in a 400-token vocabulary leaves 394+ zeros.
    That is what "sparse" means, and it is why libraries store these as sparse
    matrices rather than dense arrays.

    Note what happens to a token that is NOT in the vocabulary: nothing at all.
    It is silently dropped. That is the out-of-vocabulary (OOV) problem, and
    Part C measures how often it bites us.
    """
    # Start with an all-zero vector of length = vocabulary size. Every document
    # produces a vector of THIS SAME LENGTH regardless of how long the text is
    # -- that fixed length is precisely what the neural network requires.
    vector = [0.0] * len(vocabulary)

    for token in tokenize(text):
        # dict.get returns None for unknown tokens; `is not None` (rather than
        # a truthiness test) matters because index 0 is a legitimate column!
        index = vocabulary.get(token)
        if index is not None:
            vector[index] += 1.0

    return vector


def label_to_index(category: str) -> int:
    """Turn a category string into the integer the loss function will expect.

    This is the other half of feature extraction: the TARGET also has to be a
    number. We use the position in Module 1's fixed CATEGORIES list, so
    "Cloud Software" -> 0, "Payroll" -> 1, and so on.

    Note we do NOT one-hot encode the label. PyTorch's CrossEntropyLoss takes
    the raw class index; Module 5 explains why.
    """
    return CATEGORIES.index(category)


def build_feature_matrices(min_count: int = 1):
    """The public entry point that Modules 3-7 all call.

    Returns a dictionary containing, for each split, a list-of-lists feature
    matrix X and a list of integer labels y, plus the vocabulary itself.

    Everything here is plain Python -- no NumPy, no PyTorch. Module 3's whole
    job is to take these lists and turn them into tensors.
    """
    train, val, test = load_splits()

    # Vocabulary from TRAINING DESCRIPTIONS ONLY. See build_vocabulary's docstring.
    vocabulary = build_vocabulary([t.description for t in train], min_count=min_count)

    def encode(rows: list[Transaction]):
        X = [bag_of_words(r.description, vocabulary) for r in rows]
        y = [label_to_index(r.category) for r in rows]
        return X, y

    X_train, y_train = encode(train)
    X_val, y_val = encode(val)
    X_test, y_test = encode(test)

    return {
        "vocabulary": vocabulary,
        "train": (X_train, y_train, train),
        "val": (X_val, y_val, val),
        "test": (X_test, y_test, test),
    }


# ---------------------------------------------------------------------------
# PART B -- THE LIBRARY VERSION
# ---------------------------------------------------------------------------

def library_version(train_docs: list[str], test_docs: list[str]):
    """Reproduce Part A exactly using scikit-learn, then compare.

    scikit-learn is imported inside the function purely so that Part A remains
    demonstrably dependency-free: you could delete this whole section and the
    rest of the project would still run.
    """
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

    # To get an IDENTICAL result we have to make our hand-made decisions
    # explicit as constructor arguments. This is instructive in itself: every
    # argument below corresponds to a line of code we wrote by hand.
    #
    #   lowercase=True        <- our .lower() call
    #   token_pattern=...     <- our TOKEN_PATTERN regex
    #                            (sklearn's DEFAULT is r"(?u)\b\w\w+\b", which
    #                            silently drops all single-character tokens --
    #                            a different decision from ours!)
    #   min_df=1              <- our min_count
    vectorizer = CountVectorizer(
        lowercase=True,
        token_pattern=r"[a-z0-9]+",
        min_df=1,
    )

    # `fit` learns the vocabulary; `transform` applies it. `fit_transform` does
    # both in one pass over the training data.
    #
    # THE FIT/TRANSFORM SPLIT IS THE WHOLE POINT: you fit on train, and you
    # only ever transform val/test. Calling fit_transform on test data is the
    # library-shaped version of the leakage mistake described above.
    X_train_sparse = vectorizer.fit_transform(train_docs)
    X_test_sparse = vectorizer.transform(test_docs)

    # TF-IDF is the same counting machinery with a re-weighting on top: a token
    # that appears in almost every document (like "inv" or "pmt") gets damped,
    # while a token that appears in few documents gets boosted. We show it here
    # as a preview -- the rest of this project uses plain counts, so that the
    # model's learned weights stay easy to interpret in Module 4.
    tfidf = TfidfVectorizer(lowercase=True, token_pattern=r"[a-z0-9]+", min_df=1)
    X_train_tfidf = tfidf.fit_transform(train_docs)

    return vectorizer, X_train_sparse, X_test_sparse, tfidf, X_train_tfidf


# ---------------------------------------------------------------------------
# SCRIPT ENTRY POINT
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 72)
    print("MODULE 2: TEXT -> NUMBERS (from scratch, then with a library)")
    print("=" * 72)

    train, val, test = load_splits()
    train_docs = [t.description for t in train]
    test_docs = [t.description for t in test]

    # ======================= PART A: FROM SCRATCH ==========================
    print("\n" + "-" * 72)
    print("PART A -- FROM SCRATCH")
    print("-" * 72)

    example = train[0]
    print(f"\nOne raw description:\n    {example.description!r}")
    print(f"Tokenised:\n    {tokenize(example.description)}")

    vocabulary = build_vocabulary(train_docs, min_count=1)
    print(f"\nVocabulary built from {len(train_docs)} TRAINING documents only.")
    print(f"  Vocabulary size: {len(vocabulary)} tokens")
    print(f"  First 12 (alphabetical): {sorted(vocabulary)[:12]}")

    # Show the most frequent tokens -- these are mostly junk, which is the point.
    counts: Counter[str] = Counter()
    for doc in train_docs:
        counts.update(tokenize(doc))
    print("\n  10 most frequent tokens (note how uninformative the top ones are):")
    for token, n in counts.most_common(10):
        print(f"    {token:<16} {n:>4}")

    vector = bag_of_words(example.description, vocabulary)
    nonzero = [(tok, vector[i]) for tok, i in vocabulary.items() if vector[i] > 0]
    print(f"\nBag-of-words vector for that description:")
    print(f"  length          = {len(vector)}  (== vocabulary size, always)")
    print(f"  non-zero slots  = {len(nonzero)}")
    print(f"  sparsity        = {100 * (1 - len(nonzero) / len(vector)):.1f}% zeros")
    print(f"  the non-zeros   = {nonzero}")
    print(f"  first 20 slots  = {[int(v) for v in vector[:20]]}")

    # Demonstrate the AT&T tokenisation wart flagged near TOKEN_PATTERN.
    print("\n  A tokenisation decision made visible:")
    for oddity in ["AT&T", "SQ *BLUE BOTTLE COFFEE #4471", "e-mail hosting"]:
        print(f"    {oddity!r:<34} -> {tokenize(oddity)}")

    # ======================= PART B: LIBRARY ===============================
    print("\n" + "-" * 72)
    print("PART B -- THE SAME THING WITH scikit-learn")
    print("-" * 72)

    vectorizer, X_train_sparse, X_test_sparse, tfidf, X_train_tfidf = library_version(
        train_docs, test_docs
    )

    sk_vocab = vectorizer.get_feature_names_out()
    print(f"\nsklearn vocabulary size: {len(sk_vocab)}  (ours: {len(vocabulary)})")

    # --- The side-by-side proof ------------------------------------------
    # If our understanding is correct, the two vocabularies and the two
    # matrices must be identical. Assertions are stronger than eyeballing.
    assert list(sk_vocab) == sorted(vocabulary), "vocabularies differ!"
    print("MATCH: sklearn's vocabulary is exactly our sorted vocabulary.")

    ours = [bag_of_words(doc, vocabulary) for doc in train_docs]
    # .toarray() densifies sklearn's sparse matrix so we can compare directly.
    theirs = X_train_sparse.toarray()
    mismatches = sum(
        1
        for row_ours, row_theirs in zip(ours, theirs)
        if [int(v) for v in row_ours] != [int(v) for v in row_theirs]
    )
    assert mismatches == 0, f"{mismatches} rows differ!"
    print(f"MATCH: all {len(ours)} training vectors are numerically identical.")

    # Printing the first 25 columns would show 25 zeros and prove nothing, so
    # we print the columns that are actually non-zero for this document.
    hot = [i for i, v in enumerate(ours[0]) if v > 0]
    print("\nSide by side, one document, at its non-zero columns:")
    print(f"  doc     : {train_docs[0]!r}")
    print(f"  columns : {hot}")
    print(f"  tokens  : {[sk_vocab[i] for i in hot]}")
    print(f"  ours    : {[int(ours[0][i]) for i in hot]}")
    print(f"  sklearn : {[int(theirs[0][i]) for i in hot]}")

    # --- What the library gives you that we did not build -----------------
    print("\nWhat sklearn stores that we did not:")
    print(f"  our matrix : list of {len(ours)} Python lists x {len(vocabulary)} floats")
    print(f"               ~{len(ours) * len(vocabulary) * 8 / 1024:.0f} KB dense, all of it materialised")
    print(f"  sklearn    : {type(X_train_sparse).__name__} of shape {X_train_sparse.shape}")
    print(f"               {X_train_sparse.nnz} stored values "
          f"(~{X_train_sparse.data.nbytes / 1024:.0f} KB) -- zeros are never stored")

    # Timing. Not a fair fight (sklearn is C/Cython under the hood), but the
    # magnitude of the gap is worth seeing once.
    t0 = time.perf_counter()
    for _ in range(5):
        [bag_of_words(doc, vocabulary) for doc in train_docs]
    ours_time = (time.perf_counter() - t0) / 5

    t0 = time.perf_counter()
    for _ in range(5):
        vectorizer.transform(train_docs)
    sk_time = (time.perf_counter() - t0) / 5
    print(f"\n  transform {len(train_docs)} docs -- ours: {ours_time*1000:.1f} ms, "
          f"sklearn: {sk_time*1000:.1f} ms  ({ours_time/max(sk_time,1e-9):.1f}x)")

    # --- TF-IDF preview ---------------------------------------------------
    print("\nTF-IDF preview (same tokens, different weights):")
    print(f"  Highest IDF (rarest) tokens -- LOOK CLOSELY at what these are:")
    idf_pairs = sorted(zip(tfidf.get_feature_names_out(), tfidf.idf_),
                       key=lambda p: -p[1])
    for token, score in idf_pairs[:5]:
        print(f"    {token:<16} idf={score:.2f}")
    print(f"  Lowest IDF (common, therefore uninformative) tokens:")
    for token, score in idf_pairs[-5:]:
        print(f"    {token:<16} idf={score:.2f}")
    # An important caveat, and the reason this project sticks to raw counts:
    # the highest-IDF tokens above are the four-digit reference numbers that
    # Module 1 injected as pure noise. They are rare, so IDF calls them
    # "informative" -- but rarity is not the same thing as relevance. IDF is a
    # heuristic about document frequency, not a measure of predictive value.
    print("  ^ Note: the rarest tokens here are Module 1's random reference")
    print("    numbers. IDF rewards rarity, which is NOT the same as being")
    print("    predictive. Only the training signal in Module 5 can tell you")
    print("    which features actually matter.")

    # ======================= PART C: THE LIMITS ============================
    print("\n" + "-" * 72)
    print("PART C -- WHERE BAG-OF-WORDS BREAKS DOWN")
    print("-" * 72)

    # 1. Word order is destroyed.
    a, b = "UBER EATS", "EATS UBER"
    print(f"\n1. Word order is thrown away:")
    print(f"     {a!r} and {b!r} produce identical vectors: "
          f"{bag_of_words(a, vocabulary) == bag_of_words(b, vocabulary)}")

    # 2. Out-of-vocabulary tokens vanish.
    test_tokens = [tok for doc in test_docs for tok in tokenize(doc)]
    oov = [tok for tok in test_tokens if tok not in vocabulary]
    print(f"\n2. Out-of-vocabulary tokens are silently dropped:")
    print(f"     {len(oov)} of {len(test_tokens)} test tokens "
          f"({100*len(oov)/len(test_tokens):.1f}%) are unknown and become nothing.")
    print(f"     Examples: {sorted(set(oov))[:8]}")
    unseen = "ANTHROPIC CLAUDE API SUBSCRIPTION"
    vec = bag_of_words(unseen, vocabulary)
    print(f"     A wholly unseen vendor, {unseen!r}:")
    print(f"       non-zero slots = {sum(1 for v in vec if v > 0)} "
          f"-> the model sees an all-zero (or near-zero) input.")

    # 3. No notion of similarity between different tokens.
    # Pick two tokens that genuinely made it into the training vocabulary --
    # hard-coding a guess is how you end up printing "column None".
    related = [t for t in ("aws", "azure", "cloud", "github", "gcp") if t in vocabulary]
    tok_a, tok_b = related[0], related[1]
    print(f"\n3. Every token is an independent, orthogonal dimension:")
    print(f"     {tok_a!r} is column {vocabulary[tok_a]}, "
          f"{tok_b!r} is column {vocabulary[tok_b]}.")
    print(f"     Nothing in the representation says these two are related.")
    print(f"     The model must learn each one's weight from its own examples.")
    print(f"     THIS is the gap that word embeddings close -- and why every")
    print(f"     modern NLP model starts with an embedding layer.")

    # --- Final shapes for the next module ---------------------------------
    data = build_feature_matrices()
    Xtr, ytr, _ = data["train"]
    print("\n" + "-" * 72)
    print("HANDOFF TO MODULE 3")
    print("-" * 72)
    print(f"  X_train: {len(Xtr)} rows x {len(Xtr[0])} features (plain Python lists)")
    print(f"  y_train: {len(ytr)} integer labels in range 0..{len(CATEGORIES)-1}")
    print(f"  Module 3 turns exactly these lists into PyTorch tensors.")


if __name__ == "__main__":
    main()
