import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score
import joblib
import os
import re

def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text).strip()
    if text.startswith('"') and text.endswith('"'):
        text = text[1:-1]
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def train_sentiment_model():
    data_path = "/opt/airflow/ml/data/financial_news_sentiment.csv"
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Please ensure your CSV file is in ml/data/ directory.")
    
    try:
        df = pd.read_csv(data_path, header=None, names=['sentiment', 'text'], 
                        quoting=1, escapechar='\\', encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv(data_path, header=None, names=['sentiment', 'text'], 
                        quoting=1, escapechar='\\', encoding='latin-1')
    
    print(f"Loaded {len(df)} rows from dataset")
    print(f"Sentiment distribution:\n{df['sentiment'].value_counts()}")
    
    df['text'] = df['text'].apply(clean_text)
    df = df[df['text'].str.len() > 10].reset_index(drop=True)
    print(f"After cleaning: {len(df)} rows remaining")
    
    X = df['text']
    y = df['sentiment']
    
    vectorizer = TfidfVectorizer(
        max_features=5000,
        stop_words='english',
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True
    )
    
    X_vec = vectorizer.fit_transform(X)
    print(f"Vectorized shape: {X_vec.shape}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print("Training Random Forest model...")
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    report = classification_report(y_test, y_pred)
    
    print(f"\nModel Performance:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1-Score (weighted): {f1:.4f}")
    print(f"\nDetailed Classification Report:")
    print(report)
    
    os.makedirs("/opt/airflow/ml/models", exist_ok=True)
    joblib.dump(model, "/opt/airflow/ml/models/sentiment_model.pkl")
    joblib.dump(vectorizer, "/opt/airflow/ml/models/tfidf_vectorizer.pkl")
    
    feature_names = vectorizer.get_feature_names_out()
    with open("/opt/airflow/ml/models/feature_names.txt", "w") as f:
        f.write("\n".join(feature_names[:100]))
    
    print(f"Model and vectorizer saved to /opt/airflow/ml/models/")
    
    return {
        'accuracy': accuracy,
        'f1_score': f1,
        'classification_report': report,
        'train_size': X_train.shape[0],      # ✅ Fixed
        'test_size': X_test.shape[0]         # ✅ Fixed (also change this line)
    }

if __name__ == "__main__":
    results = train_sentiment_model()
    print(f"\nFinal model accuracy: {results['accuracy']:.4f}")