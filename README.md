# ReviewLens: GenAI Customer Feedback Analytics Pipeline

## 1. Problem Statement
An online electronics retailer receives ~10,000 product reviews per month that cannot be read manually. This pipeline automates weekly triage to tell the Head of Customer Experience **what customers are unhappy about**, **how urgent the issues are**, and **whether sentiment is improving or worsening**.

## 2. Pipeline Architecture
```text
Raw Flipkart Reviews (Dataset-SA.csv)
   │
   ▼  [01. Pandas Cleaning & Deduplication] -> 10,000 Electronics Reviews (Weeks 1–4)
   ▼  [02. Tiktoken Token & Cost Audit]    -> 16.3 avg tokens/review ($0.61/mo est.)
   ▼  [03–04. Embeddings + K-Means + PCA]  -> 384-d vectors -> 6 Named Complaint Themes
   ▼  [05. Gemini 3.5 Flash-Lite JSON]     -> Sentiment, Theme, Urgency (1–5), Summary
   ▼  [06. Scikit-Learn Evaluation]        -> 87.5% Accuracy & Confusion Matrix
   ▼  [07–08. Analytics & Executive Memo]  -> 3 Dashboard Charts + Executive_Memo.md
```

## 3. Key Results
* **Evaluation Accuracy:** **87.5%** sentiment agreement against ground-truth labels (`0.83` F1 on negative reviews, `0.94` F1 on positive reviews).
* **Cost Efficiency:** **\$0.61/month** per 10,000 reviews using `gemini-3.5-flash-lite` (vs. **\$2.60/month** on `gemini-3.5-flash`, and **\$0.00** during development on the Gemini Free Tier).
* **Top Customer Insights:**
  * **Top Complaint Driver:** `Quality` accounts for **61.1%** of all negative reviews (`4.09/5.0` avg urgency).
  * **Highest Urgency Spike:** `Delivery` issues carry the highest urgency at **4.50/5.0**.
  * **Weekly Trend:** Customer dissatisfaction is **improving**, dropping **-6.7 percentage points** from **20.0%** in Week 1 to **13.3%** in Week 4.

## 4. Visual Outputs
### Named 2D PCA Theme Map
![2D PCA Theme Map](pca_named_clusters.png)

### Executive Analytics Dashboard (3 Charts)
![Three Required Charts](three_required_charts.png)

## 5. How to Run
1. Clone this repository and install dependencies:
   ```bash
   pip install pandas numpy tiktoken sentence-transformers scikit-learn matplotlib google-genai python-dotenv
   ```
2. Add your free Google AI Studio key to a `.env` file in the root folder:
   ```text
   GEMINI_API_KEY=your_api_key_here
   ```
3. Place `Dataset-SA.csv` in the project directory and run `Week_1_Project_Gen_AI.ipynb` or `reviewlens_pipeline.py`.

## 6. Limitations & Next Steps
* **Limitations:** The Flipkart dataset lacked timestamps, so `Week 1`–`Week 4` buckets were simulated; LLM labelling was evaluated on a 120-review stratified weekly sample to stay within free-tier rate limits.
* **Next Steps:** Connect live timestamped order/review feeds, batch 20 reviews per API call to scale to all 10,000 monthly reviews in ~500 calls, and deploy an interactive Streamlit semantic search dashboard.
