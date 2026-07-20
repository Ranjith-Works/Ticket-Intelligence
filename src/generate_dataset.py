"""Phase 1 (data source): generate a realistic synthetic support-ticket dataset.

Produces category-correlated issue text so the ML model has signal, plus
intentional 'dirt' (missing values, duplicates, outliers, mixed types) so the
data-prep step has real work to do. Deterministic via RANDOM_SEED.

Run:  python -m src.generate_dataset
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import PATHS, CATEGORIES, PRIORITIES, STATUSES, PRODUCTS, RANDOM_SEED

N = 1300  # before dedup/cleaning -> comfortably > 1000 after

FIRST = ["James", "Mary", "Ravi", "Priya", "Chen", "Aisha", "Carlos", "Sofia",
         "Liam", "Emma", "Noah", "Olivia", "Arjun", "Fatima", "Yuki", "Diego",
         "Hana", "Omar", "Grace", "Leo", "Nadia", "Tom", "Sara", "Ivan"]
LAST = ["Smith", "Patel", "Wong", "Garcia", "Khan", "Johnson", "Nguyen", "Kim",
        "Silva", "Brown", "Ali", "Rossi", "Mehta", "Cohen", "Dubois", "Park",
        "Rao", "Lopez", "Haddad", "Novak"]

# Category -> issue templates. {p}=product. Vocabulary is deliberately distinct
# per category so TF-IDF + a linear/tree model can separate them.
TEMPLATES = {
    "Billing": [
        "I was charged twice for my {p} subscription this month, please review my invoice.",
        "My credit card was billed but I never received a receipt for {p}.",
        "The invoice amount for {p} does not match the plan price I signed up for.",
        "I want to understand the extra charges on my latest {p} bill.",
        "My payment for {p} failed but the amount was still deducted from my account.",
        "Requesting clarification on the pro-rated charge after upgrading {p}.",
    ],
    "Technical": [
        "The {p} dashboard is loading very slowly and sometimes times out.",
        "Reports in {p} fail to export to PDF and the page freezes.",
        "{p} keeps disconnecting from the server every few minutes.",
        "The sync feature in {p} is stuck and data is not updating.",
        "API calls to {p} are returning 500 errors intermittently.",
        "{p} crashes whenever I open the analytics module.",
    ],
    "Login": [
        "I cannot log in to {p}, it says my password is incorrect even after reset.",
        "The password reset email for {p} never arrives in my inbox.",
        "Two-factor authentication for {p} is not accepting my code.",
        "I am locked out of my {p} account after too many attempts.",
        "Single sign-on to {p} redirects me to an error page.",
        "My {p} session expires immediately after I sign in.",
    ],
    "Feature Request": [
        "Please add a dark mode option to the {p} interface.",
        "It would help if {p} supported bulk export of records to CSV.",
        "Can you add a mobile app version of {p}?",
        "I would like {p} to integrate with Google Calendar.",
        "Requesting a feature to schedule automated reports in {p}.",
        "Please allow custom user roles and permissions in {p}.",
    ],
    "Account": [
        "I need to change the email address associated with my {p} account.",
        "How do I add another team member to my {p} workspace?",
        "Please help me merge two duplicate {p} accounts.",
        "I want to downgrade my {p} plan to the free tier.",
        "How can I delete my {p} account and all associated data?",
        "I need to transfer ownership of the {p} workspace to a colleague.",
    ],
    "Bug": [
        "There is a bug in {p} where saved filters disappear after refresh.",
        "{p} shows duplicate entries in the table after I add one record.",
        "The date picker in {p} selects the wrong day by one.",
        "Uploaded files in {p} show the wrong file size.",
        "The total count in the {p} summary widget is incorrect.",
        "Notifications in {p} are sent twice for a single event.",
    ],
}

# Generic / ambiguous phrasings that could belong to several categories.
# A fraction of tickets use these so the text signal is weak -> realistic errors.
GENERIC = [
    "I'm having a problem with {p} and I need help resolving it.",
    "Something is not working correctly in {p}, please assist.",
    "I've been struggling with {p} all week, can someone look into this?",
    "Please help me with an issue I'm facing on {p}.",
    "{p} is not behaving as expected and it's affecting my work.",
    "I have a question about my {p} experience, please get back to me.",
]

# Confusable neighbours: label noise flips a category to a realistic sibling,
# mimicking inconsistent human tagging in real helpdesks.
CONFUSABLE = {
    "Bug": "Technical", "Technical": "Bug",
    "Login": "Account", "Account": "Billing",
    "Billing": "Account", "Feature Request": "Account",
}


def _typo(text: str, rng) -> str:
    """Introduce a couple of light typos to add lexical noise."""
    words = text.split()
    for _ in range(rng.integers(1, 3)):
        j = int(rng.integers(0, len(words)))
        w = words[j]
        if len(w) > 3:
            k = int(rng.integers(1, len(w) - 1))
            words[j] = w[:k] + w[k + 1:]  # drop a char
    return " ".join(words)


# Category -> priority weights (Billing/Bug/Technical skew higher urgency)
PRIO_WEIGHTS = {
    "Billing":         [0.20, 0.45, 0.35],
    "Technical":       [0.20, 0.45, 0.35],
    "Login":           [0.15, 0.40, 0.45],
    "Feature Request": [0.70, 0.25, 0.05],
    "Account":         [0.45, 0.40, 0.15],
    "Bug":             [0.25, 0.45, 0.30],
}
# Mean resolution hours by priority (High resolves fastest under SLA)
RES_MEAN = {"Low": 60, "Medium": 30, "High": 10}


def main() -> None:
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    start = pd.Timestamp("2025-07-01")
    for i in range(N):
        cat = rng.choice(CATEGORIES)
        prod = rng.choice(PRODUCTS)
        prio = rng.choice(PRIORITIES, p=PRIO_WEIGHTS[cat])
        # 15% ambiguous text, else category-specific text
        if rng.random() < 0.15:
            desc = rng.choice(GENERIC).format(p=prod)
        else:
            desc = rng.choice(TEMPLATES[cat]).format(p=prod)
        # 8% light typos
        if rng.random() < 0.08:
            desc = _typo(desc, rng)
        # 6% label noise -> a confusable sibling category
        label = cat
        if rng.random() < 0.06:
            label = CONFUSABLE.get(cat, cat)
        # created date over ~12 months for monthly-trend EDA
        created = start + pd.Timedelta(days=int(rng.integers(0, 365)),
                                       hours=int(rng.integers(0, 24)))
        res_hours = float(rng.gamma(shape=2.0, scale=RES_MEAN[prio] / 2.0))
        status = rng.choice(STATUSES, p=[0.35, 0.65])
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        rows.append({
            "Ticket ID": f"TCK-{100000 + i}",
            "Customer Name": name,
            "Product": prod,
            "Issue Description": desc,
            "Category": label,
            "Priority": prio,
            "Status": status,
            "Created Date": created,
            "Resolution Time (hrs)": round(res_hours, 2),
        })

    df = pd.DataFrame(rows)

    # ---- inject realistic dirt so data_prep has real work ----
    # 1) missing values
    for col, frac in [("Customer Name", 0.03), ("Priority", 0.02),
                      ("Resolution Time (hrs)", 0.04), ("Product", 0.015)]:
        idx = rng.choice(df.index, size=int(len(df) * frac), replace=False)
        df.loc[idx, col] = np.nan
    # 2) exact duplicate rows
    dup = df.sample(40, random_state=RANDOM_SEED)
    df = pd.concat([df, dup], ignore_index=True)
    # 3) outliers in resolution time
    oidx = rng.choice(df.index, size=12, replace=False)
    df.loc[oidx, "Resolution Time (hrs)"] = rng.uniform(800, 2000, size=12).round(2)
    # 4) mixed-type / messy strings
    midx = rng.choice(df.index, size=25, replace=False)
    df.loc[midx, "Priority"] = df.loc[midx, "Priority"].astype(str).str.upper()
    # shuffle
    df = df.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)

    PATHS.DATA_RAW.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PATHS.DATA_RAW, index=False)
    print(f"Wrote {len(df)} raw rows -> {PATHS.DATA_RAW}")
    print(df["Category"].value_counts())


if __name__ == "__main__":
    main()
