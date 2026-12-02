"""
CS-4714 Final Project - Mouhamadou Mbengue
Sentiment Classification of Nigerian Banking App Reviews:
Comparing Logistic Regression and GRU Models

HOW TO RUN
    pip install -r requirements.txt
        (or: pip install pandas numpy scikit-learn torch scipy matplotlib wordfreq)
    python code.py

    This does EVERYTHING, starting from the raw reviews in dataset.csv:
    data cleaning and preparation -> train/validation/test split -> both models (training)
    -> final evaluation (inference) on the test set and on an unseen bank -> error analysis.
    All output is printed and saved in a "results" folder next to this file.
    Runtime: about 20 minutes on a 2-core laptop CPU (no GPU needed); most of it is the GRU.
    Training times printed will differ between machines; quality scores should match the report.

    Options:
      python code.py --quick     train one GRU (seed 42) instead of three, about 8 minutes
      python code.py --try "the app keeps crashing"
                                 after one full run: classify your own review(s) with the saved
                                 models in a few seconds (no text after --try = type them one by one)

DATA: dataset.csv
    The raw dataset, unchanged: all 334,415 Google Play reviews of the mobile apps of 16 Nigerian
    banks, from the 16 files of Federal University Lokoja, "Nigerian Banks: Bank Reviews Dataset
    Collection", Hugging Face, revision 27d2b6e7d541a0b713dc8eed56b0daf27476d2a7 (Apache-2.0):
    https://huggingface.co/datasets/Federal-University-Lokoja/Bank-Review
    Columns: source_file (which of the 16 files), content (review text), score (1-5 stars), year.
    If dataset.csv is missing, code.py downloads the 16 files from that pinned revision and builds it.

AI ASSISTANCE DISCLOSURE
    This code was written with AI assistance, as allowed by the course with disclosure.
    - Claude (Anthropic) wrote this code and ran the experiments under the author's direction:
      data preparation, both models, the evaluation and the error analysis. It also made the
      first-pass categories for the 150 hand-read test errors (table in section 6).
    - ChatGPT assisted earlier with project scoping and the proposal (no code in this file).
    - The author chose the project scope, the dataset, the models and the unseen-bank extension,
      and reviewed the code and results. All results come from running this code on the real
      dataset; no data, results or annotations were invented.

SECTIONS
    0. Setup, GRU building blocks, --try             4. Embeddings + GRU (training)
    1. Data cleaning and preparation (from raw)      5. Final evaluation (test + unseen bank)
    2. Train / validation / test split               6. Error analysis
    3. Majority class + TF-IDF / logistic regression 7. Summary, saved models
"""
# ----------------------------------------------------------------------------- name-clash guard (keep first)
# Python's standard library has its own module called "code" (the debugger pdb imports it, and PyTorch
# imports pdb on some systems, e.g. Windows). Because this file is also called code.py, Python could load
# this file instead and crash with a circular import. This script needs nothing from its own folder on the
# import path, so remove that folder; "import code" then always finds Python's real module.
import os
import sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]

import argparse
import hashlib
import json
import platform
import random
import re
import statistics
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

# ----------------------------------------------------------------------------- 0. setup
try:                                    # print safely on any console (e.g. Windows)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

missing = []
for module, pip_name in [("pandas", "pandas"), ("numpy", "numpy"), ("sklearn", "scikit-learn"), ("torch", "torch"),
                         ("scipy", "scipy"), ("matplotlib", "matplotlib"), ("wordfreq", "wordfreq")]:
    try:
        __import__(module)
    except ImportError:
        missing.append(pip_name)
if missing:
    sys.exit("Missing packages: " + ", ".join(missing) +
             "\nInstall them with:  pip install pandas numpy scikit-learn torch scipy matplotlib wordfreq")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
from scipy.stats import chi2
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from wordfreq import top_n_list

HERE = Path(__file__).resolve().parent          # works wherever the folder is unzipped
DATASET = HERE / "dataset.csv"
RESULTS = HERE / "results"
SEED = 42

parser = argparse.ArgumentParser(description="Logistic regression vs GRU on Nigerian banking app reviews")
parser.add_argument("--quick", action="store_true", help="train one GRU (seed 42) instead of three")
parser.add_argument("--try", dest="try_texts", nargs="*", metavar="REVIEW",
                    help="classify your own review(s) with the saved models; no text = interactive mode")
args = parser.parse_args()
RESULTS.mkdir(exist_ok=True)

report_lines = []
def say(line=""):
    print(line, flush=True)
    report_lines.append(line)

# ----------------------------------------------------------------------------- GRU building blocks
# (defined here so that both training in section 4 and --try can use them)
PAD, UNK = 0, 1
GRU_CFG = {"max_vocab": 30_000, "min_freq": 2, "max_len": 100, "embed_dim": 100, "hidden_dim": 128,
           "dropout": 0.3, "batch_size": 64, "lr": 1e-3, "max_epochs": 10, "patience": 2, "grad_clip": 1.0}
torch.set_num_threads(2)   # fixed thread count, as in the reported runs

def tokenize(text):
    """Lowercase; words keep apostrophes ("don't" is one token); punctuation and emoji are their own tokens."""
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]", text.lower())

def build_vocab(token_lists):
    counts = Counter(tok for toks in token_lists for tok in toks)
    words = [w for w, c in counts.most_common(GRU_CFG["max_vocab"] - 2) if c >= GRU_CFG["min_freq"]]
    return {w: i + 2 for i, w in enumerate(words)}          # ids 0 and 1 are <pad> and <unk>

def batches(token_lists, labels, vocab, shuffle):
    order = list(range(len(token_lists)))
    if shuffle:
        random.shuffle(order)
    for start in range(0, len(order), GRU_CFG["batch_size"]):
        idx = order[start:start + GRU_CFG["batch_size"]]
        seqs = [[vocab.get(t, UNK) for t in token_lists[i][:GRU_CFG["max_len"]]] or [UNK] for i in idx]
        lengths = torch.tensor([len(s) for s in seqs])
        x = torch.full((len(seqs), int(lengths.max())), PAD, dtype=torch.long)
        for row, s in enumerate(seqs):
            x[row, :len(s)] = torch.tensor(s)
        yield x, lengths, torch.tensor(np.asarray(labels)[idx], dtype=torch.float32)

class GRUClassifier(nn.Module):
    """Embedding -> one GRU layer -> hidden state at the last real token -> dropout -> one logit."""
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, GRU_CFG["embed_dim"], padding_idx=PAD)
        self.gru = nn.GRU(GRU_CFG["embed_dim"], GRU_CFG["hidden_dim"], num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(GRU_CFG["dropout"])
        self.head = nn.Linear(GRU_CFG["hidden_dim"], 1)

    def forward(self, x, lengths):
        # packing gives the GRU each review's true length, so padding is never read
        packed = nn.utils.rnn.pack_padded_sequence(self.embedding(x), lengths, batch_first=True, enforce_sorted=False)
        _, h_last = self.gru(packed)
        return self.head(self.dropout(h_last[-1])).squeeze(1)

def gru_proba(model, token_lists, vocab):
    model.eval()
    out = []
    with torch.no_grad():
        for x, lengths, _ in batches(token_lists, np.zeros(len(token_lists)), vocab, shuffle=False):
            out.append(torch.sigmoid(model(x, lengths)))
    return torch.cat(out).numpy()

# ----------------------------------------------------------------------------- --try: classify your own reviews
def try_reviews(texts):
    """Classify new reviews with the models saved by a previous full run (results/models/)."""
    import joblib
    model_dir = RESULTS / "models"
    if not (model_dir / "tfidf_lr.joblib").exists() or not (model_dir / "gru_seed42.pt").exists():
        sys.exit("No saved models yet. Train them first with:  python code.py   (or: python code.py --quick)")
    lr_model = joblib.load(model_dir / "tfidf_lr.joblib")
    ckpt = torch.load(model_dir / "gru_seed42.pt", weights_only=False)
    gru = GRUClassifier(len(ckpt["vocab"]) + 2)
    gru.load_state_dict(ckpt["state_dict"])

    def show(text):
        lr_p = lr_model.predict_proba([text])[0, 1]
        gru_p = gru_proba(gru, [tokenize(text)], ckpt["vocab"])[0]
        verdict = lambda prob: "positive" if prob >= 0.5 else "negative"
        print(f'"{text}"')
        print(f"   TF-IDF + LR : {verdict(lr_p):<8}  (probability positive {lr_p:.2f})")
        print(f"   GRU         : {verdict(gru_p):<8}  (probability positive {gru_p:.2f})")
        print()

    if texts:
        for t in texts:
            show(t)
    else:
        print("Type a review and press Enter (empty line to quit).")
        while True:
            t = input("review> ").strip()
            if not t:
                break
            show(t)

if args.try_texts is not None:
    try_reviews(args.try_texts)
    sys.exit(0)


# =============================================================================
# 1. DATA CLEANING AND PREPARATION  (from the raw reviews)
# =============================================================================
say("== 1. Data cleaning and preparation ==")
RAW_FILES = ["access_reviews.csv", "ecoBank_reviews.csv", "fbn_reviews.csv", "fcmb_reviews.csv",
             "fidelityBank_reviews.csv", "gtb_reviews.csv", "jaizBank_reviews.csv", "keyStoneBank_reviews.csv",
             "polarisBank_reviews.csv", "stanbicIbtc_reviews.csv", "sterlingBank_reviews.csv", "uba_reviews.csv",
             "unionBank_reviews.csv", "unityBank_reviews.csv", "wemaBank_reviews.csv", "zenithBank_reviews.csv"]

if not DATASET.exists():   # only if dataset.csv was not supplied: download the pinned raw files
    import urllib.request
    repo = "https://huggingface.co/datasets/Federal-University-Lokoja/Bank-Review"
    revision = "27d2b6e7d541a0b713dc8eed56b0daf27476d2a7"   # pinned: the data can never silently change
    frames = []
    for name in RAW_FILES:
        say(f"downloading {name}")
        with urllib.request.urlopen(f"{repo}/resolve/{revision}/{name}") as response:
            raw_bytes = response.read()
        from io import StringIO
        df = pd.read_csv(StringIO(raw_bytes.decode("utf-8", errors="replace")), dtype=str, keep_default_na=False)
        df.insert(0, "source_file", name)
        frames.append(df[["source_file", "content", "score", "year"]])
    pd.concat(frames, ignore_index=True).to_csv(DATASET, index=False)
    say(f"saved the raw reviews as {DATASET.name}")

# --- 1a. load the raw reviews; the bank comes from the source file name
# keep_default_na=False: a review that literally says "NA" or "None" stays text
data = pd.read_csv(DATASET, dtype=str, keep_default_na=False)
data["bank"] = data["source_file"].str.replace("_reviews.csv", "", regex=False)
say(f"raw reviews: {len(data):,} from {data['bank'].nunique()} banks, years {data['year'].min()}-{data['year'].max()}")

# --- 1b. labels: 1-2 stars -> 0 (negative), 4-5 stars -> 1 (positive), 3 stars excluded; empty texts removed
data["score_num"] = pd.to_numeric(data["score"], errors="coerce")
data["norm"] = data["content"].map(lambda t: re.sub(r"\s+", " ", t.strip()).casefold())   # comparison key only
binary = data[(data["norm"] != "") & data["score_num"].isin([1, 2, 4, 5])].copy()
binary["label"] = (binary["score_num"] >= 4).astype(int)
say(f"empty reviews: {int((data['norm'] == '').sum()):,}; non-empty with 1, 2, 4 or 5 stars: {len(binary):,}")

# --- 1c. one row per normalized text; remove texts that received both labels
groups = binary.groupby("norm", sort=False).agg(
    n_rows=("label", "size"), n_labels=("label", "nunique"), label=("label", "first"), pos_share=("label", "mean"),
    content=("content", "first"), banks=("bank", lambda s: "|".join(sorted(set(s)))),
    years=("year", lambda s: "|".join(sorted(set(s)))), scores=("score", lambda s: "|".join(sorted(set(s)))),
).reset_index()
conflict = groups["n_labels"] > 1
say(f"distinct texts: {len(groups):,}; with conflicting labels: {int(conflict.sum()):,} "
    f"(covering {int(groups.loc[conflict, 'n_rows'].sum()):,} raw reviews)")
good = groups[groups["norm"] == "good"].iloc[0]
say(f'  e.g. "good" appears {int(good.n_rows):,} times, {good.pos_share:.0%} with 4-5 stars, and is removed')
cand = groups[~conflict].drop(columns=["n_labels", "pos_share"]).reset_index(drop=True)
cand["text_hash"] = cand["norm"].map(lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest())
say(f"after removing conflicting labels: {len(cand):,} ({(cand.label == 0).sum():,} negative, "
    f"{(cand.label == 1).sum():,} positive)")

# --- 1d. English filter: keep a review if >= 50% of its Latin-letter words are among the
#         50,000 most frequent English words (NFKC turns styled letters like "𝚃𝚑𝚒𝚜" into "this")
en_words = set(top_n_list("en", 50_000))
def latin_words(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", unicodedata.normalize("NFKC", text).casefold())
words = cand["content"].map(latin_words)
share = pd.Series([sum(w in en_words for w in ws) / len(ws) if ws else 0.0 for ws in words], index=cand.index)
english = cand[(words.str.len() > 0) & (share >= 0.5)].copy()
say(f"after English filter: {len(english):,} (removed {len(cand) - len(english):,})")

# --- 1e. near-duplicates: same text once punctuation, digits and emoji are ignored ("Great app!!" = "great app")
english["loose_key"] = words[english.index].str.join(" ")
english["banks"] = english.groupby("loose_key")["banks"].transform(       # banks of the whole group
    lambda s: "|".join(sorted(set("|".join(s).split("|")))))
before = len(english)
english = english[english.groupby("loose_key")["label"].transform("nunique") == 1]
english = english[~english.duplicated("loose_key", keep="first")]
say(f"after near-duplicate removal: {len(english):,} (removed {before - len(english):,})")

# --- 1f. extension: hold out Zenith Bank; drop texts it shares with other banks (not truly unseen)
HOLDOUT = "zenithBank"
has_holdout = english["banks"].str.split("|").apply(lambda b: HOLDOUT in b)
only_holdout = english["banks"] == HOLDOUT
unseen = english[only_holdout].copy()
english = english[~has_holdout].copy()
say(f"Zenith Bank held out: {len(unseen):,} reviews; shared texts dropped: {int((has_holdout & ~only_holdout).sum()):,}; "
    f"pool for the main experiment: {len(english):,}")


# =============================================================================
# 2. TRAIN / VALIDATION / TEST SPLIT  (seeded, stratified by bank and label)
# =============================================================================
say("\n== 2. Split ==")
english["bank_group"] = english["banks"].where(~english["banks"].str.contains("|", regex=False), "multi")
english["strata"] = english["bank_group"] + "_" + english["label"].astype(str)
sample, _ = train_test_split(english, train_size=100_000, stratify=english["strata"], random_state=SEED)
train, rest = train_test_split(sample, test_size=0.2, stratify=sample["strata"], random_state=SEED)
val, test = train_test_split(rest, test_size=0.5, stratify=rest["strata"], random_state=SEED)
unseen["bank_group"] = HOLDOUT
for a, b in [(train, val), (train, test), (val, test), (train, unseen), (val, unseen), (test, unseen)]:
    assert not set(a["loose_key"]) & set(b["loose_key"]), "a text appears in two sets"
assert not pd.concat([train, val, test])["banks"].str.contains(HOLDOUT).any(), "Zenith text in the main sets"
say("checked: no text or near-copy appears in two sets, and no Zenith text is in train/val/test")

def tidy(df):
    return df.sort_values("text_hash").rename(columns={"content": "text"}).reset_index(drop=True)
train, val, test, unseen = tidy(train), tidy(val), tidy(test), tidy(unseen)
EVAL_SETS = {"test": test, "unseen_zenith": unseen}
for name, df in [("train", train), ("val", val), ("test", test), ("unseen_zenith", unseen)]:
    say(f"{name:<14}{len(df):>8,} reviews   negative {(df.label == 0).sum():>6,}   positive {(df.label == 1).sum():>6,}"
        f"   ({df.label.mean():.1%} positive)")
per_bank = pd.concat([train, val, test])["bank_group"].value_counts()
say(f"reviews per bank group in the 100,000: largest {per_bank.index[0]} {per_bank.iloc[0]:,}, "
    f"smallest {per_bank.index[-1]} {per_bank.iloc[-1]:,}")
n_words = train["text"].str.split().str.len()
say(f"training review length: median {int(n_words.median())} words, 99% have {int(n_words.quantile(0.99))} or fewer")
pd.concat([df.assign(split=name) for name, df in [("train", train), ("val", val), ("test", test),
                                                    ("unseen_zenith", unseen)]])[
    ["split", "text", "label", "banks", "bank_group", "years", "scores", "text_hash"]].to_csv(
    RESULTS / "prepared_splits.csv", index=False)

def metrics(y, pred):
    rep = classification_report(y, pred, target_names=["negative", "positive"], output_dict=True, zero_division=0)
    return {"macro_f1": round(f1_score(y, pred, average="macro"), 4), "accuracy": round(accuracy_score(y, pred), 4),
            "negative": {k: round(rep["negative"][k], 4) for k in ["precision", "recall", "f1-score"]},
            "positive": {k: round(rep["positive"][k], 4) for k in ["precision", "recall", "f1-score"]},
            "confusion_rows_true_cols_pred": confusion_matrix(y, pred).tolist()}


# =============================================================================
# 3. MAJORITY CLASS + TF-IDF / LOGISTIC REGRESSION  (fit on train, choose on validation)
# =============================================================================
say("\n== 3. Majority class and TF-IDF + logistic regression ==")
majority = DummyClassifier(strategy="most_frequent").fit(train["text"], train["label"])
say(f"majority class predicts {majority.predict(['x'])[0]}; validation macro-F1 "
    f"{f1_score(val.label, majority.predict(val.text), average='macro'):.4f}")

def make_lr(ngram, C):
    # TF-IDF features come from training text only. No stop-word removal, so "not", "no", "never" stay.
    return make_pipeline(TfidfVectorizer(ngram_range=ngram, min_df=2, sublinear_tf=True),
                         LogisticRegression(C=C, max_iter=2000, solver="liblinear", random_state=SEED))

grid = []   # small, fixed tuning budget: 2 n-gram ranges x 3 values of C
for ngram in [(1, 1), (1, 2)]:
    for C in [0.25, 1.0, 4.0]:
        model = make_lr(ngram, C).fit(train["text"], train["label"])
        f1 = f1_score(val["label"], model.predict(val["text"]), average="macro")
        grid.append({"ngram_range": ngram, "C": C, "val_macro_f1": round(f1, 4), "n_features": len(model[0].vocabulary_)})
        say(f"  ngrams {ngram}, C={C}: validation macro-F1 {f1:.4f} ({len(model[0].vocabulary_):,} features)")
best = max(grid, key=lambda g: g["val_macro_f1"])
t0 = time.perf_counter()
lr = make_lr(best["ngram_range"], best["C"]).fit(train["text"], train["label"])
lr_train_s = time.perf_counter() - t0
say(f"selected ngrams {best['ngram_range']}, C={best['C']}; trained in {lr_train_s:.2f} s")
names = np.array(lr[0].get_feature_names_out())
coef = lr[1].coef_[0]
say("strongest positive features: " + ", ".join(names[np.argsort(coef)[-15:][::-1]]))
say("strongest negative features: " + ", ".join(names[np.argsort(coef)[:15]]))


# =============================================================================
# 4. EMBEDDINGS + GRU  (vocabulary from train, early stopping on validation)
# =============================================================================
say("\n== 4. Embeddings + GRU ==")
train_tokens = [tokenize(t) for t in train["text"]]
val_tokens = [tokenize(t) for t in val["text"]]
vocab = build_vocab(train_tokens)
y_train, y_val = train["label"].to_numpy(), val["label"].to_numpy()
say(f"vocabulary {len(vocab) + 2:,} entries; {np.mean([len(t) > GRU_CFG['max_len'] for t in train_tokens]):.1%} "
    f"of training reviews truncated at {GRU_CFG['max_len']} tokens")

seeds = [42] if args.quick else [42, 1, 2]
gru_models, gru_runs = {}, {}
for seed in seeds:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = GRUClassifier(len(vocab) + 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=GRU_CFG["lr"])
    loss_fn = nn.BCEWithLogitsLoss()
    best_f1, best_state, bad_epochs, history = -1.0, None, 0, []
    t_start = time.perf_counter()
    for epoch in range(1, GRU_CFG["max_epochs"] + 1):
        model.train()
        for x, lengths, y in batches(train_tokens, y_train, vocab, shuffle=True):
            optimizer.zero_grad()
            loss = loss_fn(model(x, lengths), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRU_CFG["grad_clip"])
            optimizer.step()
        val_f1 = f1_score(y_val, (gru_proba(model, val_tokens, vocab) >= 0.5).astype(int), average="macro")
        history.append(round(val_f1, 4))
        say(f"  seed {seed}, epoch {epoch}: validation macro-F1 {val_f1:.4f}")
        if val_f1 > best_f1:                         # keep the best epoch
            best_f1, bad_epochs = val_f1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= GRU_CFG["patience"]:
                break
    model.load_state_dict(best_state)
    gru_models[seed] = model
    gru_runs[seed] = {"train_seconds": round(time.perf_counter() - t_start, 1), "best_epoch": history.index(max(history)) + 1,
                      "val_macro_f1": round(best_f1, 4)}
    say(f"  seed {seed}: best epoch {gru_runs[seed]['best_epoch']}, validation macro-F1 {best_f1:.4f}, "
        f"{gru_runs[seed]['train_seconds']} s")
n_params = sum(p.numel() for p in gru_models[42].parameters())


# =============================================================================
# 5. FINAL EVALUATION (inference): frozen models, test set and unseen Zenith Bank, used once
# =============================================================================
say("\n== 5. Final evaluation ==")
final = {}
for set_name, df in EVAL_SETS.items():
    y = df["label"].to_numpy()
    res = {"majority_class": metrics(y, majority.predict(df["text"]))}
    t0 = time.perf_counter()
    lr_prob = lr.predict_proba(df["text"])[:, 1]             # includes the TF-IDF transform
    res["tfidf_lr"] = metrics(y, (lr_prob >= 0.5).astype(int))
    res["tfidf_lr"]["inference_seconds"] = round(time.perf_counter() - t0, 3)
    df["lr_prob"] = lr_prob
    for seed, model in gru_models.items():
        t0 = time.perf_counter()
        prob = gru_proba(model, [tokenize(t) for t in df["text"]], vocab)   # includes tokenization
        res[f"gru_seed{seed}"] = metrics(y, (prob >= 0.5).astype(int))
        res[f"gru_seed{seed}"]["inference_seconds"] = round(time.perf_counter() - t0, 3)
        df[f"gru{seed}_prob"] = prob
    final[set_name] = res

    say(f"\n{set_name}: {len(df):,} reviews ({(y == 0).sum():,} negative / {(y == 1).sum():,} positive)")
    say(f"{'model':<22}{'macro-F1':>9}{'accuracy':>10}{'neg F1':>8}{'pos F1':>8}{'pos recall':>11}")
    for key, label in [("majority_class", "majority class"), ("tfidf_lr", "TF-IDF + LR")] + \
                      [(f"gru_seed{s}", f"GRU seed {s}") for s in gru_models]:
        r = res[key]
        say(f"{label:<22}{r['macro_f1']:>9.3f}{r['accuracy']:>10.3f}{r['negative']['f1-score']:>8.3f}"
            f"{r['positive']['f1-score']:>8.3f}{r['positive']['recall']:>11.3f}")
    if len(gru_models) > 1:
        f1s = [res[f"gru_seed{s}"]["macro_f1"] for s in gru_models]
        say(f"{'GRU mean +/- sd':<22}{statistics.mean(f1s):>9.3f} +/- {statistics.stdev(f1s):.3f}")

    # McNemar's test (continuity correction) on reviews where exactly one model is wrong
    lr_wrong = (lr_prob >= 0.5).astype(int) != y
    gru_wrong = (df["gru42_prob"].to_numpy() >= 0.5).astype(int) != y
    only_lr, only_gru = int((lr_wrong & ~gru_wrong).sum()), int((~lr_wrong & gru_wrong).sum())
    stat = (abs(only_lr - only_gru) - 1) ** 2 / (only_lr + only_gru)
    res["mcnemar"] = {"only_lr_wrong": only_lr, "only_gru_wrong": only_gru, "chi2": round(stat, 2), "p": round(chi2.sf(stat, 1), 3)}
    say(f"McNemar LR vs GRU (seed 42): only LR wrong {only_lr}, only GRU wrong {only_gru}, "
        f"chi-square {stat:.2f}, p = {chi2.sf(stat, 1):.3f}")

    pred_cols = ["text", "label", "banks", "scores", "text_hash", "lr_prob"] + [f"gru{s}_prob" for s in gru_models]
    df[pred_cols].round(4).to_csv(RESULTS / f"predictions_{set_name}.csv", index=False)

say("\ncost on this machine (times depend on the hardware):")
say(f"  TF-IDF + LR: training {lr_train_s:.2f} s, predicting 10,000 test reviews "
    f"{final['test']['tfidf_lr']['inference_seconds']:.2f} s, {len(names) + 1:,} parameters")
say(f"  GRU: training {[gru_runs[s]['train_seconds'] for s in gru_models]} s per run, predicting 10,000 test reviews "
    f"{statistics.mean(final['test'][f'gru_seed{s}']['inference_seconds'] for s in gru_models):.2f} s, "
    f"{n_params:,} parameters")

# confusion matrices
fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.4))
for ax, (set_name, key, title) in zip(axes.flat, [
        ("test", "tfidf_lr", "TF-IDF + LR, main test"), ("test", "gru_seed42", "GRU (seed 42), main test"),
        ("unseen_zenith", "tfidf_lr", "TF-IDF + LR, unseen Zenith Bank"),
        ("unseen_zenith", "gru_seed42", "GRU (seed 42), unseen Zenith Bank")]):
    cm = final[set_name][key]["confusion_rows_true_cols_pred"]
    top = max(map(max, cm))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=top * 1.1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i][j]:,}", ha="center", va="center", fontsize=12, color="white" if cm[i][j] > top / 2 else "black")
    ax.set_xticks([0, 1], ["negative", "positive"]); ax.set_yticks([0, 1], ["negative", "positive"])
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label (star rating)"); ax.set_title(title, fontsize=10)
fig.tight_layout()
fig.savefig(RESULTS / "confusion_matrices.png", dpi=200)
plt.close(fig)


# =============================================================================
# 6. ERROR ANALYSIS (GRU = seed 42)
# =============================================================================
say("\n== 6. Error analysis ==")
NEGATION = re.compile(r"\b(?:not|no|never|nothing|none|nobody|cannot|can't|cant|don't|dont|doesn't|doesnt|"
                      r"didn't|didnt|isn't|isnt|won't|wont|wasn't|wasnt|n't)\b")
CONTRAST = re.compile(r"\b(?:but|however|although|though|except|yet)\b")
PIDGIN = re.compile(r"\b(?:dey|abeg|wetin|una|wahala|oga|sef|comot|abi|na wa|e no|no dey|dem|shey|sha|o|ooo|jare|mtchew)\b")
for set_name, df in EVAL_SETS.items():
    text = df["text"].str.lower()
    types = {
        "all reviews": pd.Series(True, index=df.index),
        "negation": text.str.contains(NEGATION),
        "contrast (but, however...)": text.str.contains(CONTRAST),
        "very short (1-3 words)": df["text"].str.split().str.len() <= 3,
        "truncated (>100 tokens)": df["text"].map(lambda t: len(tokenize(t))) > GRU_CFG["max_len"],
        "Pidgin markers": text.str.contains(PIDGIN),
    }
    lr_wrong = (df["lr_prob"] >= 0.5).astype(int) != df["label"]
    gru_wrong = (df["gru42_prob"] >= 0.5).astype(int) != df["label"]
    say(f"{set_name}: error rate by review type")
    say(f"  {'type':<28}{'reviews':>8}{'LR':>8}{'GRU':>8}")
    for name, mask in types.items():
        say(f"  {name:<28}{int(mask.sum()):>8,}{lr_wrong[mask].mean():>8.1%}{gru_wrong[mask].mean():>8.1%}")

# 150 random test errors were read by hand and given one category each. This is a human annotation,
# so it cannot be computed; it is stored here as (first 12 characters of text_hash + category letter).
MANUAL_CATEGORIES = {"A": "text contradicts the rating", "B": "no clear sentiment (question, request, name)",
                     "C": "mixed opinion", "D": "genuine model error"}
MANUAL_LABELS = """
43f07d6312a9B c8d18b3ee96cD ff0f627566c9D 114099011981D d083006e752eB 613fae9235daA
db35afc7a39bA c66de6e38edfC 447f5dded0aaD 4c929acb3a83A 2cabf9f3b259D e01616319b15B
f2f851e47dc5D 990b5ebaa6ccA 318354abaca3D 20c618f1bde3D 37ea18f4dd60D e7d96fdb6d92C
b4c65b30bfafA 8cbc41d845c5D d22efea9d300B 360c5944d6b0D 9c2f9e3190b0C 273689b5d528D
96d2c170d8f3B 3e2d5412a2a6A 4d8ef2e033deB b919b8ea7f63A 204094731654D 48d26b30f83aA
6042efe0cbcaA 0b797ec963c7A 8dc3cc9b853cC 45e48703fd8dD c68a6d1a85efB 04793800f886C
af313fa72e8bA 654c9adbc331C 3be2735929d4A 5b1c479665c5A c5a2298e4d60A b2f8624686f0A
cd53e43ac959A ee1d29d2be85A f0a6aa98650fB 0a1aa6e30b9fA 734ddb05abbdA cf0deca361f2D
0e9b832d12ebB 7ba7ffd24e59D 19720badd347C b7bc32de9bf9D 34fe5c250f86A 1de5cdffd318A
292f5db77e5bA 1690b2eca45cD e1a98a8eeb2fC 678a7bc17126A 0b061a092ec8D aa0887084a68A
9f0333fdaa8cA 0b693b156842D a4fcec5c20c3A 6d600a651455A 5442a204b6ceD f60ec06ddd98A
9f6a7e81a9e3C d49fceb9343eD 9945edeaa3f5D 5cef9c9f6b39B 7b62fad3413eA 1ddcdf6bc75fD
1608b0c34a63B 780239fdaacfB 68672cbfa28eA 50a19f635d3cC 7b7aad79c0cbD 50d3acc5a148A
6da326a52754B 15bc3e1ded64A d552f27eb2f2D 693fb490b072A 748c376a5a7dA 1007f25f58ecB
3929636c9392A bea1db13de1eC 4cd1a73064d7C 788f0886b1c3D d585f7b954adA 749ef84d6106C
1d617351bca9D cd4ea284188eB 463c47dc21a2A 625456bd0759C 21924d2eeb7cA 8971e97e9775A
9fa10f992bf2D d27f487a2604A a297b7e5c64bA eee39e400297D 141e2f67323eA 872b903c2ce4A
90465a56a136A bc31fb98235eA cae88bd8715dA 094f775a396eA 5ca345c9db14A 9b7d0e9d32b2D
c0c3cf8ffa96A 2f459bcf10a0D b391a42fc481D d476e02d00fbD acc771c12a51A 992f4cd756a8B
46383d3d7f87B 0a48b4c43abfD feaec06a6ca4D ee644a79e736B a9dc6047a46dD 2f058443d50fB
60a6992f24c7A 2979beaf4b52D 1a657b387f6fA 5345f71fd9b3A e837844c2cdaD 8227977c7319A
e9a0d6e7ab3dB 296cba382eb1C 6aeadd675dc3A e344573f719eD 4059dcb01360D 6bda88cd0055D
bf91175d1f7fD 27086418b56eC bed2fe03af13B 3bda3af3ac7fD 76a8ab4392e0D 4f8243ff2850B
bf619577db05A ce040e6af9b3B 2c7c58c92a01A 60b4d9f4f667A 83f2f8eff9c7A 1ef3477b9eceD
b995c9a2da41B 90f20c0c7a5cA 6e9eb8de721aD f0f5c73274c7C e2740e46630eC 132ed2498610A
""".split()
manual = {code[:12]: MANUAL_CATEGORIES[code[12]] for code in MANUAL_LABELS}
t = test.assign(h=test["text_hash"].str[:12])
t = t[t["h"].isin(manual)].copy()
t["category"] = t["h"].map(manual)
lr_w = (t["lr_prob"] >= 0.5).astype(int) != t["label"]
gru_w = (t["gru42_prob"] >= 0.5).astype(int) != t["label"]
t["wrong"] = np.where(lr_w & gru_w, "both wrong", np.where(lr_w, "LR only", np.where(gru_w, "GRU only", "neither")))
say(f"\nhand-read categories of {len(t)} random test errors (which model was wrong is recomputed here):")
table = pd.crosstab(t["category"], t["wrong"], margins=True, margins_name="total")
say(table.to_string())


# =============================================================================
# 7. SUMMARY, SAVED MODELS
# =============================================================================
summary = {"environment": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
                           "sklearn": sklearn.__version__, "torch": torch.__version__,
                           "torch_threads": torch.get_num_threads()},
           "tfidf_lr_grid": [{**g, "ngram_range": list(g["ngram_range"])} for g in grid],
           "tfidf_lr_selected": {"ngram_range": list(best["ngram_range"]), "C": best["C"], "train_seconds": round(lr_train_s, 2)},
           "gru_config": GRU_CFG, "gru_parameters": n_params, "gru_runs": {str(k): v for k, v in gru_runs.items()},
           "final_evaluation": final}
(RESULTS / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
(RESULTS / "results.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
import joblib
(RESULTS / "models").mkdir(exist_ok=True)
joblib.dump(lr, RESULTS / "models" / "tfidf_lr.joblib")
for seed, model in gru_models.items():
    torch.save({"state_dict": model.state_dict(), "vocab": vocab}, RESULTS / "models" / f"gru_seed{seed}.pt")
say("\nTrained models saved in results/models/. Try your own reviews with:  python code.py --try \"your review\"")
say(f"Done. Results saved in {RESULTS}")
