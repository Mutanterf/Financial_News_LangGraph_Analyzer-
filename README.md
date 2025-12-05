# Financial News Sentiment Analysis Pipeline

A production-ready Airflow pipeline that analyzes real-time financial news headlines using a hybrid approach:  
**Machine Learning model** (trained on financial sentiment data)  
**Qwen LLM** (via DashScope API) for contextual validation  
**LangGraph** for robust, stateful workflow orchestration  
**MarketAux API** for live English-language financial news  

Generates actionable market outlooks (bullish/bearish/neutral) with explainable dual-prediction reports.

---

##  Architecture Overview

```
┌─────────────────┐     ┌──────────────────────┐     ┌──────────────────┐
│  MarketAux API  │────▶│   Airflow DAG (DAG)  │────▶│ PostgreSQL (meta)│
└─────────────────┘     └──────────┬───────────┘     └──────────────────┘
                                   │
              ┌────────────────────▼────────────────────┐
              │           LangGraph Workflow            │
              │                                         │
              │  ┌─────────────┐    ┌──────────────┐    │
              │  │ ML Model    │    │ Qwen LLM     │    │
              │  │ (RandomForest) │ │ (qwen-max)   │    │
              │  └──────┬──────┘    └──────┬───────┘    │
              │         └────────┬─────────┘           │
              │          ┌───────▼───────┐             │
              │          │  Ensemble &   │             │
              │          │  Aggregation  │             │
              │          └───────┬───────┘             │
              └──────────────────▼─────────────────────┘
                                 │
                   ┌─────────────▼─────────────┐
                   │ Markdown Report (ml/data/)│
                   │ • ML + Qwen predictions   │
                   │ • Market outlook          │
                   │ • Confidence scores       │
                   └───────────────────────────┘
```

---

##  Features

- **Real-time news ingestion**: Fetches latest English financial headlines from [MarketAux API](https://marketaux.com)
- **Dual-prediction engine**:
  - **ML Model**: Trained on labeled financial news (TF-IDF + RandomForest)
  - **Qwen LLM**: Validates sentiment using financial reasoning (`qwen-max`)
- **Fallback logic**: Uses curated sample headlines if API fails or returns insufficient data
- **Explainable output**: Side-by-side comparison of ML vs. LLM predictions
- **Airflow-native**: Full DAG lifecycle (train → analyze → report), XComs, retries, logging
- **Local persistence**: All outputs saved to `ml/data/` for review

---

##  Project Structure

```
financial-news-pipeline/
├── docker-compose.yml          # Services: Airflow + PostgreSQL
├── Dockerfile                  # Custom Airflow image
├── .env                        # API keys (optional — keys also hardcoded in graph.py)
├── requirements.txt            # Dependencies
│
├── dags/
│   └── financial_news_pipeline.py  # Main DAG definition
│
├── agents/
│   └── graph.py                # LangGraph workflow (ML + Qwen + Ensemble)
│
├── ml/
│   ├── train_model.py          # Train sentiment model (TF-IDF + RandomForest)
│   ├── predict_news.py         # Batch prediction utility
│   └── data/
│       ├── financial_news_sentiment.csv  # Training data (format: "label,text")
│       ├── sentiment_model.pkl           # Trained model (auto-saved)
│       ├── tfidf_vectorizer.pkl          # Vectorizer
│       ├── predicted_news.json           # Output: predictions
│       ├── workflow_state.json           # Output: full state
│       └── analysis_report.md           # Output: human-readable report
│
└── test_prediction.py          # Local test script (optional)
```

---

##  Setup & Run

### 1. Prerequisites
- Docker & Docker Compose
- Python 3.9+ (for local testing)

### 2. Configure (Optional)
While API keys are hardcoded in `agents/graph.py`, you may create `.env` for flexibility:
```env
DASHSCOPE_API_KEY=sk-e8a6e836df1a4b49878340d2aa59d0e6
# MARKETAUX_API_TOKEN is hardcoded; no need to set here
```

### 3. Build & Launch
```bash
# Build image and start services
docker-compose up --build

# Access Airflow UI
open http://localhost:8080  # login: admin / Mika2u7w
```

### 4. Run the Pipeline
1. In Airflow UI, unpause the DAG `financial_news_analysis_pipeline`
2. Click the **play button** to trigger manually
3. Wait ~1–2 minutes for completion

### 5. View Results
Check your local `ml/data/` directory:
```bash
ls -l ml/data/
cat ml/data/analysis_report.md
```

Sample output (`analysis_report.md`):
```markdown
# Financial Market Sentiment Report (ML + Qwen)

**Analysis Date**: 2025-11-26 10:30  
**News Titles Analyzed**: 5 (3 from MarketAux API)  
**Overall Market Outlook**: **BULLISH**

## Predictions Summary
| Title | ML Sentiment (Confidence) | Qwen Sentiment |
|-------|----------------------------|----------------|
| Trump wins 2024, markets surge globally | positive (0.82) | positive |
| Amazon.com mulls new multi-billion... | neutral (0.51) | positive |
| Market Soars to Record Highs... | positive (0.77) | positive |
```

---

##  Customization

| Task | How To |
|------|--------|
| **Add more news sources** | Extend `fetch_marketaux_news()` with RSS/NewsAPI fallback |
| **Improve ML model** | Update `ml/train_model.py` (e.g., use BERT, fix class imbalance) |
| **Change LLM** | Replace `ChatTongyi` with `ChatOpenAI`, `ChatAnthropic`, etc. |
| **Adjust ensemble logic** | Modify `combine_and_summarize()` (e.g., weighted voting) |
| **Store results in DB** | Add PostgreSQL insert in `generate_final_report` DAG task |

---

##  Sample Training Data Format (`ml/data/financial_news_sentiment.csv`)

```csv
neutral,"According to Gran , the company has no plans to move all production to Russia..."
negative,"The international electronic industry company Elcoteq has laid off tens of employees..."
positive,"With the new production plant the company would increase its capacity..."
```

> Ensure labels are exactly: `positive`, `negative`, `neutral`



