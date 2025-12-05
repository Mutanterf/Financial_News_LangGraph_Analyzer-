import pandas as pd
import joblib
import os
import numpy as np
from typing import List, Dict

def predict_sentiment(articles: List[Dict]) -> List[Dict]:
    model_path = "/opt/airflow/ml/models/sentiment_model.pkl"
    vectorizer_path = "/opt/airflow/ml/models/tfidf_vectorizer.pkl"
    
    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        raise FileNotFoundError("Model or vectorizer not found. Please train the model first.")
    
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    
    texts = []
    valid_indices = []
    
    for i, article in enumerate(articles):
        if 'content' in article and article['content'] and len(article['content'].strip()) > 10:
            texts.append(article['content'].strip())
            valid_indices.append(i)
    
    if not texts:
        print("No valid articles to predict sentiment for")
        return articles
    
    print(f"Predicting sentiment for {len(texts)} articles")
    
    X = vectorizer.transform(texts)
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    classes = model.classes_
    
    for i, idx in enumerate(valid_indices):
        article = articles[idx]
        article['predicted_sentiment'] = predictions[i]
        pred_class_idx = np.where(classes == predictions[i])[0][0]
        article['confidence'] = float(probabilities[i][pred_class_idx])
        article['sentiment_probabilities'] = {
            class_name: float(prob) 
            for class_name, prob in zip(classes, probabilities[i])
        }
    
    return articles

def batch_predict_sentiment(texts: List[str]) -> List[Dict]:
    model_path = "/opt/airflow/ml/models/sentiment_model.pkl"
    vectorizer_path = "/opt/airflow/ml/models/tfidf_vectorizer.pkl"
    
    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        raise FileNotFoundError("Model or vectorizer not found. Please train the model first.")
    
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    
    X = vectorizer.transform(texts)
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    classes = model.classes_
    
    results = []
    for i, text in enumerate(texts):
        pred_class_idx = np.where(classes == predictions[i])[0][0]
        results.append({
            'text': text[:100] + "..." if len(text) > 100 else text,
            'predicted_sentiment': predictions[i],
            'confidence': float(probabilities[i][pred_class_idx]),
            'all_probabilities': {
                class_name: float(prob) 
                for class_name, prob in zip(classes, probabilities[i])
            }
        })
    
    return results