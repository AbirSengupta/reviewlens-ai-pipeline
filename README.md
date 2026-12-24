# ReviewLens: AI Customer Experience & Review Triage Pipeline

An end-to-end NLP and LLM analytics pipeline built to process **10,000 monthly Flipkart electronics reviews** and give the Head of Customer Experience a weekly brief answering:
1. **What are customers unhappy about?** (`Quality` drives **61.1%** of all negative reviews)
2. **How urgent is it?** (**11.7%** of reviews carry high/critical urgency `>= 4`, with `Delivery` averaging **4.50/5.0** urgency)
3. **Is it getting better or worse?** (**Improving**, down **-6.7 percentage points** from `20.0%` in Week 1 to `13.3%` in Week 4)

---

### Pipeline Architecture & Results
* **Data Cleaning & Sampling (`pandas`):** Deduplicated and normalized Flipkart electronics reviews into a 10,000-review monthly cohort across Weeks 1–4.
* **Token & Cost Audit (`tiktoken`):** Audited token usage (`16.3` avg tokens/review) and compared monthly production costs for 10,000 reviews:
  * `gemini-3.5-flash-lite`: **$0.61/month**
  * `gemini-3.5-flash`: **$2.60/month**
  * Development cost on Gemini Free Tier: **$0.00**
* **Theme Discovery (`all-MiniLM-L6-v2` + `KMeans` + `PCA`):** Generated 384-d embeddings locally, ran cosine similarity search, and mapped 6 named themes in 2D PCA (`pca_named_clusters.png`).
* **Structured JSON Labelling & Evaluation (`Gemini 3.5 Flash-Lite`):** Extracted `sentiment`, `theme`, `urgency (1–5)`, and a 12-word `summary`, achieving **87.5% sentiment agreement accuracy** (`0.83` negative F1, `0.94` positive F1).

---

### Repository Contents
* `Week_1_Project_Gen_AI.ipynb` — Complete end-to-end Jupyter Notebook
* `Executive_Memo.md` — One-page weekly brief with top three recommendations
* `pca_named_clusters.png` — 2D PCA theme map with named clusters
* `three_required_charts.png` — Theme by sentiment, urgency distribution, and weekly trend charts
