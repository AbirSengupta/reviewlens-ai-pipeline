"""
ReviewLens: AI Customer Experience & Review Triage Pipeline
End-to-end NLP & Gemini LLM pipeline triaging 10,000 monthly Flipkart electronics reviews.
"""

import json
import os
import time
import warnings
from dotenv import load_dotenv
from google import genai
from google.genai import types
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import tiktoken

warnings.filterwarnings("ignore")

# ==========================================
# STEP 01: LOAD, CLEAN & DEDUPLICATE DATA
# ==========================================
df = pd.read_csv("Dataset-SA.csv", encoding="utf-8", on_bad_lines="skip")
df.columns = df.columns.str.strip().str.lower()

df["product_price"] = (
    df["product_price"]
    .astype(str)
    .str.replace("₹", "", regex=False)
    .str.replace(",", "", regex=False)
    .str.strip()
)
df["product_price"] = pd.to_numeric(df["product_price"], errors="coerce")
df["rate"] = pd.to_numeric(df["rate"], errors="coerce")

text_cols = ["product_name", "review", "summary", "sentiment"]
for col in text_cols:
  df[col] = df[col].where(df[col].isna(), df[col].astype(str).str.strip())

df.replace(["", "nan", "NaN", "None", "null", "NULL"], np.nan, inplace=True)
df.dropna(subset=["sentiment"], inplace=True)
df.dropna(subset=["review", "summary"], how="all", inplace=True)

df["review"] = df["review"].fillna("")
df["summary"] = df["summary"].fillna("")


def clean_text(text):
  if not isinstance(text, str):
    return ""
  text = text.replace("<br>", " ").replace("<br/>", " ").replace("<br />", " ")
  text = " ".join(text.split())
  if text.lower().endswith("read more"):
    text = text[:-9].strip()
  return text


df["product_name"] = df["product_name"].apply(clean_text)
df["review"] = df["review"].apply(clean_text)
df["summary"] = df["summary"].apply(clean_text)
df["sentiment"] = df["sentiment"].str.lower()


def combine_review_parts(row):
  s, r = row["summary"], row["review"]
  if not s:
    return r
  if not r or s.lower() == r.lower():
    return s
  return f"{s}. {r}" if s[-1] not in ".!?" else f"{s} {r}"


df["review_text"] = df.apply(combine_review_parts, axis=1)
df = df[df["review_text"].str.len() > 0].copy()

df["_dedupe_key"] = (
    df["product_name"].str.lower() + "||" + df["review_text"].str.lower()
)
df.drop_duplicates(subset=["_dedupe_key"], keep="first", inplace=True)
df.drop(columns=["_dedupe_key"], inplace=True)
df.reset_index(drop=True, inplace=True)

# ==========================================
# STEP 02: FILTER ELECTRONICS, SAMPLE 10K & TOKEN AUDIT
# ==========================================
electronics_keywords = (
    r"\b(?:phone|smartphone|mobile|laptop|earphone|earphones|headphone|headphones|"
    r"earbud|earbuds|charger|cable|power bank|smartwatch|watch|tv|television|"
    r"speaker|speakers|bluetooth|tablet|camera|router|mouse|keyboard|monitor|"
    r"usb|adapter|trimmer|hair dryer|iron|cooler|ac|air conditioner|refrigerator|fridge|vacuum)\b"
)
df_elec = df[
    df["product_name"].str.contains(
        electronics_keywords, case=False, regex=True, na=False
    )
].copy()

for col in ["product_name", "review_text"]:
  df_elec[col] = (
      df_elec[col]
      .str.encode("ascii", "ignore")
      .str.decode("ascii")
      .str.strip()
  )

df_sample = df_elec.sample(
    n=min(10_000, len(df_elec)), random_state=42
).reset_index(drop=True)
np.random.seed(42)
df_sample["week"] = np.random.choice(
    ["Week 1", "Week 2", "Week 3", "Week 4"], size=len(df_sample)
)

enc = tiktoken.get_encoding("o200k_base")
df_sample["n_tokens"] = df_sample["review_text"].apply(
    lambda t: len(enc.encode(str(t)))
)

avg_tok = df_sample["n_tokens"].mean()
in_tok_10k = 10_000 * (avg_tok + 350)
out_tok_10k = 10_000 * 60

cost_table = pd.DataFrame([
    {
        "Model": "gemini-3.5-flash-lite (Small / Fast)",
        "Input $/1M": 0.10,
        "Output $/1M": 0.40,
        "Est. Monthly Cost (10k reviews)": (
            f"${(in_tok_10k*0.10 + out_tok_10k*0.40)/1e6:,.2f}"
        ),
        "Dev Cost (Free Tier)": "$0.00",
    },
    {
        "Model": "gemini-3.5-flash (Larger / Reasoning)",
        "Input $/1M": 0.30,
        "Output $/1M": 2.50,
        "Est. Monthly Cost (10k reviews)": (
            f"${(in_tok_10k*0.30 + out_tok_10k*2.50)/1e6:,.2f}"
        ),
        "Dev Cost (Free Tier)": "$0.00",
    },
])
print(cost_table)

# ==========================================
# STEPS 03-04: EMBEDDINGS, SIMILARITY & CLUSTERING
# ==========================================
model = SentenceTransformer("all-MiniLM-L6-v2")
X = model.encode(
    df_sample["review_text"].tolist(),
    normalize_embeddings=True,
    show_progress_bar=False,
    batch_size=128,
)

q = model.encode(["my order never arrived"], normalize_embeddings=True)[0]
df_sample["sim_delivery"] = X @ q

df_sample["cluster"] = KMeans(
    n_clusters=6, n_init=10, random_state=42
).fit_predict(X)
df_sample[["pc1", "pc2"]] = PCA(n_components=2, random_state=42).fit_transform(
    X
)

cluster_names = {
    0: "C0: Value & General Praise",
    1: "C1: High Satisfaction / Quality",
    2: "C2: Positive Product Experience",
    3: "C3: Audio & Battery Issues",
    4: "C4: Hardware & Display Defects",
    5: "C5: Poor Value / Bad Experience",
}

plt.figure(figsize=(10, 6))
for c, name in cluster_names.items():
  sub = df_sample[df_sample["cluster"] == c]
  plt.scatter(sub["pc1"], sub["pc2"], label=name, alpha=0.5, s=15)
plt.title(
    "2D Theme Map (PCA) with Named Clusters", fontsize=13, fontweight="bold"
)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig("pca_named_clusters.png", dpi=150)

# ==========================================
# STEP 05: STRUCTURED JSON LABELLING (GEMINI)
# ==========================================
load_dotenv(override=True)
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODELS = ["gemini-3.5-flash-lite", "gemini-3.5-flash"]

SYSTEM = """You label customer reviews for an electronics retailer.
Return ONLY JSON: {"sentiment": "positive|neutral|negative",
"theme": "delivery|quality|battery|price|support|usability",
"urgency": 1-5, "summary": "max 12 words"}.
If unsure, choose the closest theme. Never invent facts."""


def label(review: str) -> dict:
  for attempt in range(4):
    model_name = MODELS[attempt % len(MODELS)]
    try:
      r = client.models.generate_content(
          model=model_name,
          contents=review,
          config=types.GenerateContentConfig(
              system_instruction=SYSTEM,
              temperature=0,
              response_mime_type="application/json",
          ),
      )
      return json.loads(r.text)
    except Exception:
      time.sleep(4 * (attempt + 1))
  raise RuntimeError("API retry limit exceeded.")


df_llm = (
    df_sample.groupby("week", group_keys=False)
    .apply(lambda g: g.sample(n=30, random_state=42))
    .reset_index(drop=True)
)
weeks = ["Week 1", "Week 2", "Week 3", "Week 4"]
df_llm["week"] = [w for w in weeks for _ in range(30)]

results = []
for _, row in df_llm.iterrows():
  try:
    res = label(row["review_text"])
  except Exception:
    res = {
        "sentiment": None,
        "theme": None,
        "urgency": None,
        "summary": None,
    }
  results.append(res)
  time.sleep(1.5)

df_labeled = pd.concat(
    [df_llm, pd.DataFrame(results).add_prefix("llm_")], axis=1
)
df_labeled.to_csv("labeled_reviews.csv", index=False)

# ==========================================
# STEP 06: EVALUATION
# ==========================================
eval_df = df_labeled.dropna(subset=["sentiment", "llm_sentiment"]).copy()
acc = accuracy_score(eval_df["sentiment"], eval_df["llm_sentiment"])
print(f"Sentiment Agreement Accuracy: {acc:.1%}")
print(
    classification_report(
        eval_df["sentiment"], eval_df["llm_sentiment"], zero_division=0
    )
)

labels = ["positive", "neutral", "negative"]
cm = confusion_matrix(
    eval_df["sentiment"], eval_df["llm_sentiment"], labels=labels
)
print(
    pd.DataFrame(
        cm,
        index=[f"Actual_{l}" for l in labels],
        columns=[f"Pred_{l}" for l in labels],
    )
)

# ==========================================
# STEPS 07-08: ANALYTICS CHARTS & EXECUTIVE MEMO
# ==========================================
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

pd.crosstab(df_labeled["llm_theme"], df_labeled["llm_sentiment"]).plot(
    kind="bar",
    stacked=True,
    ax=axes[0],
    color={"negative": "#d9534f", "neutral": "#f0ad4e", "positive": "#5cb85c"},
)
axes[0].set_title("1. Theme by Sentiment", fontweight="bold")
axes[0].tick_params(axis="x", rotation=30)

df_labeled["llm_urgency"].value_counts().reindex(list(range(1, 6)), fill_value=0
).plot(kind="bar", ax=axes[1], color="#0275d8", edgecolor="black")
axes[1].set_title("2. Urgency Score Distribution", fontweight="bold")
axes[1].tick_params(axis="x", rotation=0)

weekly = (
    df_labeled.groupby("week")
    .agg(
        total=("review_text", "count"),
        neg=("llm_sentiment", lambda s: (s == "negative").sum()),
    )
    .reindex(["Week 1", "Week 2", "Week 3", "Week 4"])
)
weekly["neg_pct"] = (weekly["neg"] / weekly["total"] * 100).round(1)

axes[2].plot(
    weekly.index, weekly["neg_pct"], marker="o", color="#d9534f", linewidth=2.5
)
axes[2].set_title("3. Weekly Negative-Review Trend (%)", fontweight="bold")
axes[2].set_ylim(0, max(weekly["neg_pct"]) + 15)
axes[2].grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("three_required_charts.png", dpi=150)
