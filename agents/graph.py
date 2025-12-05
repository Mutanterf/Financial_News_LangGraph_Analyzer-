# agents/graph.py
from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, END
from ml.predict_news import batch_predict_sentiment
import os
import requests
from datetime import datetime

os.environ["DASHSCOPE_API_KEY"] = DASHSCOPE_API_KEY

from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate

qwen_chat = ChatTongyi(
    model="qwen-max",
    dashscope_api_key=DASHSCOPE_API_KEY,
    temperature=0.0 
)

qwen_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a financial analyst. Analyze the market sentiment of the following news headline. Respond ONLY with one word: 'positive', 'negative', or 'neutral'."),
    ("user", "Headline: {title}")
])

SAMPLE_TITLES = [
    "Tech stocks surge after NVIDIA beats earnings expectations",
    "Oil prices plunge 5% on weak global demand forecasts",
    "Federal Reserve holds rates steady, signals potential cut in September",
    "Retail sales jump 0.7% in September, showing consumer strength",
    "Bitcoin drops 10% as SEC delays ETF decision"
]

def fetch_marketaux_news():
    try:
        response = requests.get(
            "https://api.marketaux.com/v1/news/all",
            params={
                "api_token": MARKETAUX_API_TOKEN,
                "limit": 10,
                "language": "en"
            },
            timeout=10
        )
        response.raise_for_status()
        data = response.json()
        return [article["title"] for article in data.get("data", []) if article.get("title")]
    except Exception:
        return []

class NewsAnalysisState(TypedDict):
    news_titles: List[str]
    ml_predictions: List[Dict]
    qwen_predictions: List[str]
    combined_results: List[Dict]
    market_outlook: str
    workflow_status: str

def predict_with_ml_model(state: NewsAnalysisState) -> Dict[str, Any]:
    titles = state["news_titles"]
    if not titles:
        return {"ml_predictions": [], "workflow_status": "failed", "error": "No titles"}
    try:
        return {"ml_predictions": batch_predict_sentiment(titles)}
    except Exception as e:
        return {"ml_predictions": [], "workflow_status": "failed", "error": f"ML error: {e}"}

def predict_with_qwen(state: NewsAnalysisState) -> Dict[str, Any]:
    if state.get("workflow_status") == "failed":
        return state
    qwen_labels = []
    for title in state["news_titles"]:
        try:
            label = (qwen_prompt | qwen_chat).invoke({"title": title}).content.strip().lower()
            if "positive" in label:
                qwen_labels.append("positive")
            elif "negative" in label:
                qwen_labels.append("negative")
            else:
                qwen_labels.append("neutral")
        except Exception:
            qwen_labels.append("neutral")
    return {"qwen_predictions": qwen_labels}

def combine_and_summarize(state: NewsAnalysisState) -> Dict[str, Any]:
    if state.get("workflow_status") == "failed":
        return state

    ml_preds = state["ml_predictions"]
    qwen_preds = state["qwen_predictions"]
    titles = state["news_titles"]

    combined = []
    bullish = bearish = 0

    for i, title in enumerate(titles):
        ml = ml_preds[i] if i < len(ml_preds) else {}
        qwen = qwen_preds[i] if i < len(qwen_preds) else "neutral"
        ml_sent = ml.get("predicted_sentiment", "neutral")
        ml_conf = round(ml.get("confidence", 0.0), 2)

        combined.append({
            "title": title,
            "ml_sentiment": ml_sent,
            "ml_confidence": ml_conf,
            "qwen_sentiment": qwen
        })

        if ml_sent == "positive" or qwen == "positive":
            bullish += 1
        if ml_sent == "negative" or qwen == "negative":
            bearish += 1

    outlook = "bullish" if bullish > bearish else "bearish" if bearish > bullish else "neutral"
    return {
        "combined_results": combined,
        "market_outlook": outlook,
        "workflow_status": "completed"
    }

def create_news_analysis_graph():
    workflow = StateGraph(NewsAnalysisState)
    workflow.add_node("ml_predict", predict_with_ml_model)
    workflow.add_node("qwen_predict", predict_with_qwen)
    workflow.add_node("combine", combine_and_summarize)
    workflow.set_entry_point("ml_predict")
    workflow.add_edge("ml_predict", "qwen_predict")
    workflow.add_edge("qwen_predict", "combine")
    workflow.add_edge("combine", END)
    return workflow.compile()

def analyze_financial_news(query: str = "finance", hours_back: int = 24) -> Dict[str, Any]:
    real_titles = fetch_marketaux_news()
    all_titles = real_titles[:5] if real_titles else []
    while len(all_titles) < 5 and SAMPLE_TITLES:
        for s in SAMPLE_TITLES:
            if len(all_titles) >= 5:
                break
            if s not in all_titles:
                all_titles.append(s)

    initial_state = {
        "news_titles": all_titles,
        "ml_predictions": [],
        "qwen_predictions": [],
        "combined_results": [],
        "market_outlook": "",
        "workflow_status": "running"
    }

    result = create_news_analysis_graph().invoke(initial_state)
    result["predicted_articles"] = result["combined_results"]
    result["final_report"] = f"""# Financial Market Sentiment Report (ML + Qwen)

**Analysis Date**: {datetime.now().strftime('%Y-%m-%d %H:%M')}
**News Titles Analyzed**: {len(result['news_titles'])} ({len(real_titles)} from MarketAux API)
**Overall Market Outlook**: **{result['market_outlook'].upper()}**

## Predictions Summary
| Title | ML Sentiment (Confidence) | Qwen Sentiment |
|-------|----------------------------|----------------|
""" + "\n".join([
        f"| {r['title'][:80]}{'...' if len(r['title']) > 80 else ''} | {r['ml_sentiment']} ({r['ml_confidence']}) | {r['qwen_sentiment']} |"
        for r in result['combined_results']
    ]) + "\n\n> Combined analysis using trained ML model and Qwen LLM."

    return result