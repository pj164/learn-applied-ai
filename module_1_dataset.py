"""
MODULE 1 -- Synthetic dataset generation
========================================

CONCEPT THIS MODULE TEACHES: *the data comes first*.

Before any PyTorch appears, we need a dataset. In a real accounting product the
input is a bank/card feed: a short, noisy, abbreviated merchant string, and the
job is to assign it a chart-of-accounts category. We are going to synthesise
that dataset ourselves so the whole project is reproducible on any laptop with
no real (and therefore confidential) accounting data involved.

Run it:

    uv run python module_1_dataset.py

What you should see: category counts, a train/validation/test split, and a
sample of generated descriptions written to data/*.csv so you can eyeball them.

Read module_1_concept_notes.md for the theory (label taxonomies, class balance,
why we hold out a test set, what "reproducible" actually requires).
"""

from __future__ import annotations

# `csv` writes properly-quoted CSV files (descriptions contain commas).
import csv
# `dataclass` gives us a tiny typed record type with almost no boilerplate.
from dataclasses import dataclass
# `Path` is the modern way to build filesystem paths; it works on any OS.
from pathlib import Path
# `random` is Python's pseudo-random generator. "Pseudo" is the important word:
# given the same starting seed it produces the exact same sequence forever,
# which is what makes this dataset reproducible.
import random


# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

# THE most important line in this file for reproducibility. Every random choice
# below is drawn from a generator seeded with this number, so you and I and
# future-you all get byte-identical datasets. Change it and you get a different
# (but statistically similar) dataset -- a useful thing to try later when you
# want to check that your results are not a fluke of one particular draw.
SEED = 42

# How many transactions to generate per category. 90 x 10 = 900 rows total.
# Deliberately small: the entire project must train in seconds on a CPU.
N_PER_CATEGORY = 90

# What fraction of transactions use an AMBIGUOUS vendor -- one that genuinely
# belongs to more than one category (see AMBIGUOUS_VENDORS below). This is the
# knob that decides how hard the problem is. At 0.0 the task is nearly a lookup
# table and any model scores ~99%; at 0.25 there is real, irreducible
# uncertainty for Module 6's confusion matrix to expose.
AMBIGUOUS_RATE = 0.25

# What fraction of descriptions get truncated the way a real bank feed
# truncates them, sometimes cutting off the only informative token.
TRUNCATION_RATE = 0.08

# How to divide the data. See the concept notes for why three splits and not
# two. These must sum to 1.0.
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

# Where the generated CSVs go. The directory is gitignored -- the data is
# always regenerable from the seed, so there is no reason to store it in git.
DATA_DIR = Path(__file__).parent / "data"


# ---------------------------------------------------------------------------
# THE LABEL TAXONOMY -- our miniature chart of accounts
# ---------------------------------------------------------------------------

# These 10 strings are the *classes* our model will eventually choose between.
# The order matters and is fixed forever: later modules turn a category into an
# integer by taking its index in this list ("Payroll" -> 1). If you reorder
# this list, every previously-trained model becomes nonsense.
CATEGORIES = [
    "Cloud Software",
    "Payroll",
    "Travel",
    "Meals & Entertainment",
    "Office Supplies",
    "Professional Fees",
    "Marketing & Advertising",
    "Rent & Facilities",
    "Utilities & Telecom",
    "Bank Fees & Interest",
]


# Vendor names / keywords that typically appear on a statement line for each
# category. Note the deliberate overlaps between categories -- "UBER" appears
# under Travel, "UBER EATS" under Meals. That kind of near-collision is exactly
# what makes this a real classification problem rather than a lookup table,
# and it is what Module 6's confusion matrix will expose.
VENDORS: dict[str, list[str]] = {
    "Cloud Software": [
        "AWS", "AMAZON WEB SERVICES", "MICROSOFT AZURE", "GOOGLE CLOUD",
        "GITHUB", "ATLASSIAN", "DATADOG", "FIGMA", "SLACK", "NOTION",
        "VERCEL", "MONGODB ATLAS", "OPENAI", "TWILIO", "SENTRY",
    ],
    "Payroll": [
        "GUSTO", "ADP PAYROLL", "PAYCHEX", "RIPPLING", "DEEL",
        "SALARY RUN", "CONTRACTOR PAYMENT", "PAYROLL TAX", "WISE PAYOUT",
        "EMPLOYEE REIMBURSEMENT",
    ],
    "Travel": [
        "DELTA AIR LINES", "UNITED AIRLINES", "MARRIOTT", "HILTON HOTELS",
        "AIRBNB", "UBER TRIP", "LYFT RIDE", "EXPEDIA", "AMTRAK",
        "HERTZ RENTAL CAR", "BRITISH AIRWAYS", "INDIGO AIRLINES",
    ],
    "Meals & Entertainment": [
        "STARBUCKS", "UBER EATS", "DOORDASH", "CHIPOTLE", "PRET A MANGER",
        "TEAM LUNCH", "OLIVE GARDEN", "GRUBHUB", "BLUE BOTTLE COFFEE",
        "CLIENT DINNER", "SWIGGY", "ZOMATO",
    ],
    "Office Supplies": [
        "STAPLES", "OFFICE DEPOT", "AMAZON", "IKEA", "BEST BUY",
        "PRINTER PAPER", "APPLE STORE", "DELL", "LOGITECH", "WB MASON",
    ],
    "Professional Fees": [
        "LEGAL RETAINER", "DELOITTE", "KPMG", "AUDIT FEE", "NOTARY SERVICES",
        "MCKINSEY", "CONSULTING INVOICE", "PATENT FILING", "BOOKKEEPING SERVICES",
        "TAX PREPARATION",
    ],
    "Marketing & Advertising": [
        "GOOGLE ADS", "META ADS", "LINKEDIN ADS", "HUBSPOT", "MAILCHIMP",
        "SPONSORED POST", "TRADE SHOW BOOTH", "SEO AGENCY", "X ADS",
        "PRINT FLYERS",
    ],
    "Rent & Facilities": [
        "WEWORK", "REGUS", "OFFICE LEASE", "PROPERTY MGMT LLC",
        "JANITORIAL SERVICE", "BUILDING MAINTENANCE", "PARKING GARAGE RENT",
        "STORAGE UNIT", "SECURITY SERVICES",
    ],
    "Utilities & Telecom": [
        "COMCAST BUSINESS", "VERIZON WIRELESS", "AT&T", "PACIFIC GAS ELECTRIC",
        "CITY WATER DEPT", "VODAFONE", "SPECTRUM INTERNET", "ELECTRIC BILL",
        "AIRTEL BROADBAND",
    ],
    "Bank Fees & Interest": [
        "WIRE TRANSFER FEE", "MONTHLY SERVICE CHARGE", "STRIPE FEE",
        "OVERDRAFT FEE", "INTEREST CHARGE", "FX CONVERSION FEE",
        "CARD PROCESSING FEE", "LOAN INTEREST", "ACH RETURN FEE",
    ],
}

# ---------------------------------------------------------------------------
# THE AMBIGUOUS VENDORS -- where the real difficulty lives
# ---------------------------------------------------------------------------
#
# Every vendor in VENDORS above belongs to exactly one category, which makes
# those rows almost trivially separable: see the token, know the answer.
#
# Real bank feeds are not like that. The SAME merchant string legitimately
# maps to different accounts depending on what was actually bought, and the
# statement line does not say. "AMAZON" is office chairs on Monday and EC2
# instances on Tuesday. A human bookkeeper resolves this with context the feed
# does not contain (the amount, the department, last month's coding).
#
# Each entry maps a vendor to {category: relative frequency}. The frequencies
# are deliberately UNEVEN, so the model has a majority class to learn for each
# ambiguous vendor -- which is exactly the right behaviour, and which produces
# a directional, readable pattern in Module 6's confusion matrix.
#
# This creates IRREDUCIBLE ERROR: no model, however good, can get all of these
# right, because the information needed is not in the input. Recognising the
# difference between "my model is bad" and "this example is unanswerable" is
# one of the most valuable skills in applied ML, and Module 6 is built on it.
AMBIGUOUS_VENDORS: dict[str, dict[str, float]] = {
    # Retail giant: mostly office purchases, sometimes AWS billed as "AMAZON".
    "AMAZON": {"Office Supplies": 0.65, "Cloud Software": 0.35},
    # Hardware, or iCloud/Developer Program subscriptions.
    "APPLE": {"Office Supplies": 0.60, "Cloud Software": 0.40},
    # A bare "UBER" with no TRIP/EATS suffix: could be either.
    "UBER": {"Travel": 0.55, "Meals & Entertainment": 0.45},
    # Google Cloud, or Google Ads -- same merchant string.
    "GOOGLE": {"Cloud Software": 0.50, "Marketing & Advertising": 0.50},
    # Processing fees, or the Stripe subscription itself.
    "STRIPE": {"Bank Fees & Interest": 0.70, "Cloud Software": 0.30},
    # Office 365, or a Surface laptop.
    "MICROSOFT": {"Cloud Software": 0.65, "Office Supplies": 0.35},
    # A desk membership, or a day pass while travelling.
    "WEWORK": {"Rent & Facilities": 0.75, "Travel": 0.25},
    # Phone bill, or a handset purchase.
    "VERIZON": {"Utilities & Telecom": 0.70, "Office Supplies": 0.30},
    # Ads, or a Recruiter seat used by the people team.
    "LINKEDIN": {"Marketing & Advertising": 0.60, "Payroll": 0.40},
    # Card-reader fees, or the coffee bought through a Square terminal.
    "SQUARE": {"Bank Fees & Interest": 0.55, "Meals & Entertainment": 0.45},
    # A consultant's invoice, or an agency's.
    "CONSULTING GROUP": {"Professional Fees": 0.70, "Marketing & Advertising": 0.30},
    # Corporate card settlement: bank charge, or the trip it paid for.
    "AMEX PAYMENT": {"Bank Fees & Interest": 0.60, "Travel": 0.40},
}


def _ambiguous_candidates(category: str) -> tuple[list[str], list[float]]:
    """Which ambiguous vendors can appear under `category`, and how often.

    Returns parallel lists suitable for random.choices(population, weights=...).
    Built by inverting AMBIGUOUS_VENDORS.
    """
    vendors, weights = [], []
    for vendor, distribution in AMBIGUOUS_VENDORS.items():
        if category in distribution:
            vendors.append(vendor)
            weights.append(distribution[category])
    return vendors, weights


# Real statement lines are mangled by payment processors. These prefixes are
# the kind of junk that gets glued onto a merchant name in practice.
PREFIXES = ["", "", "", "SQ *", "TST* ", "PAYPAL *", "POS DEBIT ", "ACH DEBIT ", "CHECKCARD "]

# ...and these are the kinds of suffixes: reference numbers, cities, dates.
CITIES = ["SAN FRANCISCO CA", "NEW YORK NY", "AUSTIN TX", "LONDON GB",
          "BENGALURU IN", "SEATTLE WA", "TORONTO ON", "SINGAPORE SG"]

# Sentence-shaped templates. Each one is a different "dialect" of statement
# line. `{vendor}` is filled with a vendor string, the rest with noise.
TEMPLATES = [
    "{prefix}{vendor}",
    "{prefix}{vendor} #{ref}",
    "{prefix}{vendor} INV #{ref}",
    "{prefix}{vendor} {city}",
    "{prefix}{vendor} INVOICE {ref} {city}",
    "{prefix}{vendor} PMT ID {ref}",
    "{prefix}{vendor} - MONTHLY SUBSCRIPTION",
    "{prefix}{vendor} REF{ref}",
    "{prefix}{vendor} {month} {year}",
    "PAYMENT TO {vendor} {ref}",
]

MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
          "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


# Some unambiguous vendors CONTAIN an ambiguous vendor as a substring
# ("AMAZON WEB SERVICES" contains "AMAZON", "UBER TRIP" contains "UBER"). This
# map lets main() exclude those when it wants to show only the genuinely
# ambiguous, bare-string rows.
VENDORS_CONTAINING: dict[str, list[str]] = {
    "AMAZON": ["AMAZON WEB SERVICES"],
    "UBER": ["UBER TRIP", "UBER EATS"],
    "GOOGLE": ["GOOGLE CLOUD", "GOOGLE ADS"],
    "STRIPE": ["STRIPE FEE"],
}


# ---------------------------------------------------------------------------
# THE RECORD TYPE
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Transaction:
    """One labelled example: the raw statement text plus its true category.

    `frozen=True` makes instances immutable, which is a cheap way to guarantee
    that no later module accidentally mutates the dataset underneath itself.
    """
    description: str
    category: str


# ---------------------------------------------------------------------------
# GENERATION
# ---------------------------------------------------------------------------

def _make_description(rng: random.Random, vendor: str) -> str:
    """Wrap a vendor name in one randomly-chosen layer of statement-line noise.

    `rng` is passed in rather than using the global `random` module so that the
    randomness is explicitly scoped and reproducible. Any function that takes
    its generator as an argument is trivially testable.
    """
    template = rng.choice(TEMPLATES)

    text = template.format(
        prefix=rng.choice(PREFIXES),
        vendor=vendor,
        # A 4-digit reference number: pure noise, carries no signal about the
        # category. We include it on purpose so that later modules have to
        # cope with (and ideally ignore) uninformative tokens.
        ref=rng.randint(1000, 9999),
        city=rng.choice(CITIES),
        month=rng.choice(MONTHS),
        year=rng.choice([2024, 2025]),
    )

    # Roughly one line in five arrives lower-cased instead of upper-cased.
    # This forces us to think about case normalisation in Module 2.
    if rng.random() < 0.2:
        text = text.lower()

    # Bank feeds truncate. A fixed-width legacy field chops the line at some
    # arbitrary point, which sometimes removes the only token that identified
    # the category. These rows are a second source of irreducible error, and a
    # realistic one -- anyone who has looked at a real bank export has seen it.
    if rng.random() < TRUNCATION_RATE:
        text = text[:rng.randint(9, 16)]

    # `.strip()` because some prefixes end in a space and some templates start
    # with one; we do not want leading/trailing whitespace in the data.
    return text.strip()


def generate_dataset(seed: int = SEED,
                     n_per_category: int = N_PER_CATEGORY) -> list[Transaction]:
    """Build the full labelled dataset.

    Returns a flat list of `Transaction` records. The dataset is *balanced*:
    every category gets exactly `n_per_category` examples. Real accounting data
    is wildly imbalanced (thousands of software charges, three bank fees), but
    starting balanced removes one confounding variable while you are learning
    -- see the concept notes for what changes when it is not.
    """
    # One generator, seeded once. Every random draw in this function descends
    # from it, so the whole dataset is a deterministic function of `seed`.
    rng = random.Random(seed)

    rows: list[Transaction] = []

    for category in CATEGORIES:
        vendors = VENDORS[category]
        ambiguous, ambiguous_weights = _ambiguous_candidates(category)

        for _ in range(n_per_category):
            # Most rows use a vendor unique to this category (an easy example).
            # AMBIGUOUS_RATE of them instead use a shared vendor, weighted so
            # that each shared vendor has a majority category. Because every
            # category draws from the same shared pool, the SAME vendor string
            # ends up labelled differently in different rows -- which is the
            # whole point.
            if ambiguous and rng.random() < AMBIGUOUS_RATE:
                vendor = rng.choices(ambiguous, weights=ambiguous_weights, k=1)[0]
            else:
                vendor = rng.choice(vendors)

            rows.append(
                Transaction(description=_make_description(rng, vendor),
                            category=category)
            )

    # Shuffle so the file is not ordered by category. If we left it sorted,
    # a naive (non-stratified) split would put whole categories in one split.
    rng.shuffle(rows)
    return rows


# ---------------------------------------------------------------------------
# SPLITTING
# ---------------------------------------------------------------------------

def split_dataset(
    rows: list[Transaction],
    seed: int = SEED,
) -> tuple[list[Transaction], list[Transaction], list[Transaction]]:
    """Split into train / validation / test, *stratified* by category.

    "Stratified" means we split each category separately and then recombine, so
    every split ends up with the same category proportions as the whole. If we
    split the shuffled list blindly we could, by bad luck, end up with a test
    set containing almost no Payroll examples, and our measured accuracy on
    Payroll would be meaningless noise.

    Why three splits?
      - train: the model fits its weights on this.
      - validation: we watch this during training to see if we are overfitting
        and to make choices (how long to train, how big the model is).
      - test: touched exactly once, at the very end, in Module 6. It is our
        only honest estimate of performance on data nobody tuned against.
    """
    rng = random.Random(seed + 1)  # A different stream from the generation one.

    train: list[Transaction] = []
    val: list[Transaction] = []
    test: list[Transaction] = []

    for category in CATEGORIES:
        # All rows belonging to this one category...
        bucket = [r for r in rows if r.category == category]
        # ...shuffled, so the split is not influenced by generation order.
        rng.shuffle(bucket)

        n = len(bucket)
        n_train = int(n * TRAIN_FRACTION)
        n_val = int(n * VAL_FRACTION)
        # Whatever is left goes to test. Computing it by subtraction rather
        # than by another int() guarantees no row is silently dropped.

        train.extend(bucket[:n_train])
        val.extend(bucket[n_train:n_train + n_val])
        test.extend(bucket[n_train + n_val:])

    # Shuffle each split so that consumers reading it sequentially (e.g. a
    # training loop with shuffle disabled) do not see all of one class in a row.
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)

    return train, val, test


# ---------------------------------------------------------------------------
# PERSISTENCE
# ---------------------------------------------------------------------------

def save_csv(rows: list[Transaction], path: Path) -> None:
    """Write records to a two-column CSV so you can open and inspect them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # newline="" is the documented way to open a file for the csv module; it
    # stops Windows from writing doubled line endings.
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["description", "category"])  # header row
        for row in rows:
            writer.writerow([row.description, row.category])


def load_splits() -> tuple[list[Transaction], list[Transaction], list[Transaction]]:
    """Convenience entry point used by EVERY later module.

    Rather than reading the CSV files (which would make Module 3 depend on
    Module 1 having been run first), we simply regenerate. Because generation
    is seeded, regenerating is guaranteed to produce the identical dataset --
    that is the whole point of a fixed seed. Every module is therefore
    standalone and runnable in any order.
    """
    return split_dataset(generate_dataset())


# ---------------------------------------------------------------------------
# SCRIPT ENTRY POINT
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 72)
    print("MODULE 1: SYNTHETIC TRANSACTION DATASET")
    print("=" * 72)

    rows = generate_dataset()
    print(f"\nGenerated {len(rows)} transactions across {len(CATEGORIES)} categories.")

    # --- Show a handful of raw examples -----------------------------------
    print("\n--- 12 random examples (this is what the model will see) ---")
    for row in rows[:12]:
        # :<48 left-pads the description to 48 chars so the columns line up.
        print(f"  {row.description:<48} -> {row.category}")

    # --- Class balance ----------------------------------------------------
    print("\n--- Examples per category ---")
    for category in CATEGORIES:
        count = sum(1 for r in rows if r.category == category)
        # A crude ASCII bar chart. Module 7 will do this properly with
        # matplotlib; for now, printing is enough to verify balance.
        bar = "#" * (count // 3)
        print(f"  {category:<26} {count:>4}  {bar}")

    # --- Split ------------------------------------------------------------
    train, val, test = split_dataset(rows)
    print("\n--- Splits ---")
    total = len(train) + len(val) + len(test)
    for name, split in [("train", train), ("validation", val), ("test", test)]:
        pct = 100 * len(split) / total
        print(f"  {name:<12} {len(split):>4} rows ({pct:.1f}%)")
    # Sanity check: splitting must never lose or duplicate a row.
    assert total == len(rows), "split lost rows!"

    # Verify stratification actually worked, on the smallest split.
    print("\n--- Test-set composition (should be ~equal across categories) ---")
    for category in CATEGORIES:
        count = sum(1 for r in test if r.category == category)
        print(f"  {category:<26} {count:>4}")

    # --- The ambiguous vendors, and the ceiling they impose ---------------
    print("\n--- Ambiguous vendors: the SAME string, different correct labels ---")
    for vendor in ["AMAZON", "UBER", "GOOGLE", "STRIPE"]:
        matching = [r for r in rows
                    if vendor in r.description.upper()
                    and not any(v in r.description.upper()
                                for v in VENDORS_CONTAINING.get(vendor, []))]
        seen: dict[str, str] = {}
        for row in matching:
            seen.setdefault(row.category, row.description)
        print(f"  {vendor}:")
        for category, description in list(seen.items())[:3]:
            print(f"    {description:<46} -> {category}")

    # Quantify the ceiling this imposes. For each ambiguous vendor, even a
    # perfect model can only ever predict its most common category, so its
    # minority rows are guaranteed losses.
    print("\n--- The irreducible error this creates ---")
    ambiguous_rows = 0
    unavoidable_errors = 0.0
    for vendor, distribution in AMBIGUOUS_VENDORS.items():
        count = sum(1 for r in rows if r.description.upper().find(vendor) >= 0)
        ambiguous_rows += count
        # Best possible strategy: always answer the majority category.
        unavoidable_errors += count * (1 - max(distribution.values()))
    print(f"  ~{ambiguous_rows} of {len(rows)} rows use an ambiguous vendor.")
    print(f"  A PERFECT model still gets ~{unavoidable_errors:.0f} of them wrong,")
    print(f"  because the statement line does not contain the answer.")
    print(f"  Rough accuracy ceiling: ~{100 * (1 - unavoidable_errors / len(rows)):.0f}%.")
    print("  Module 6 checks how close our model gets to that ceiling -- which is")
    print("  a far more useful question than 'is the accuracy high'.")

    # Truncated rows: a second source of unanswerable examples.
    truncated = [r for r in rows if len(r.description) <= 16][:6]
    print("\n--- Short rows (some genuinely truncated mid-vendor, some just short) ---")
    for row in truncated:
        print(f"    {row.description:<20} -> {row.category}")

    # --- Save -------------------------------------------------------------
    save_csv(train, DATA_DIR / "transactions_train.csv")
    save_csv(val, DATA_DIR / "transactions_val.csv")
    save_csv(test, DATA_DIR / "transactions_test.csv")
    print(f"\nWrote CSVs to {DATA_DIR}/ -- open them and have a look.")

    # --- Prove reproducibility --------------------------------------------
    # Generating twice with the same seed must give identical data. If this
    # assertion ever fires, something non-deterministic crept in.
    again = generate_dataset()
    assert rows == again, "generation is not reproducible!"
    print("Reproducibility check passed: regenerating with the same seed gives")
    print("byte-identical data, which is why later modules can just call")
    print("load_splits() instead of reading these files.")


# The standard Python guard: this block runs when you execute the file
# directly, but NOT when a later module does `import module_1_dataset`.
# That is what lets each module be both a script and a library.
if __name__ == "__main__":
    main()
