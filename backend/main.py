from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import joblib
import re
import time
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from scipy.sparse import hstack
import numpy as np
import os
import warnings

warnings.filterwarnings('ignore')

app = FastAPI(title="Multilingual Sentiment API", description="API for predicting sentiment of English and Hindi reviews", version="1.0")

# Setup CORS for the React Frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for models
model = None
vectorizer = None
scaler = None

@app.on_event("startup")
def load_models():
    global model, vectorizer, scaler
    try:
        model = joblib.load('model.pkl')
        vectorizer = joblib.load('tfidf.pkl')
        scaler = joblib.load('scaler.pkl')
        print("Successfully loaded model.pkl, tfidf.pkl, and scaler.pkl")
    except Exception as e:
        print(f"FAILED TO LOAD MODELS: {e}")
        print(f"Current working dir: {os.getcwd()}")
        print(f"Files in dir: {os.listdir()}")

# Instantiate text processors
analyzer = SentimentIntensityAnalyzer()
lemmatizer = WordNetLemmatizer()

# Pre-load stopwords
try:
    eng_stopwords = set(stopwords.words('english'))
except: # In case download failed
    nltk.download('stopwords')
    eng_stopwords = set(stopwords.words('english'))

hin_stopwords = {'की', 'है', 'और', 'से', 'में', 'का', 'को', 'पर', 'कि', 'एक', 'ने', 'यह', 'लिए', 'भी', 'इस', 'हो'}

class PredictRequest(BaseModel):
    text: str
    language: int = 0  # 0 for English, 1 for Hindi

# Preprocessing Functions
def upper_ratio(t):
    if not t: return 0.0
    u = sum(1 for c in t if c.isupper())
    return u / len(t)

def get_vader_score(text, lang_id):
    if lang_id == 0:
        return analyzer.polarity_scores(str(text))['compound']
    else:
        return 0.0

def preprocess_text(text, lang_id):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\b\d+\b', '', text)
    text = re.sub(r'[^\w\s\u0900-\u097F]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    tokens = word_tokenize(text)
    if lang_id == 0:
        tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in eng_stopwords]
    else:
        tokens = [w for w in tokens if w not in hin_stopwords]
    return ' '.join(tokens)

@app.get("/health")
def health_check():
    return {"status": "ok", "models_loaded": model is not None}

@app.post("/predict")
def predict_sentiment(req: PredictRequest):
    if model is None or vectorizer is None or scaler is None:
        raise HTTPException(status_code=500, detail="Models are not loaded correctly.")
        
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")
        
    # 1. Feature Extraction (Numeric)
    exclamation_count = text.count('!')
    u_ratio = upper_ratio(text)
    lexicon_sentiment = get_vader_score(text, req.language)
    
    # 2. String Cleaning
    clean_text = preprocess_text(text, req.language)
    word_count = len(clean_text.split())
    if word_count == 0:
        word_count = 1
        
    # 3. Vectorize Text
    x_tfidf = vectorizer.transform([clean_text])
    
    # 4. Scale Numeric Features
    # The scaler expects exactly these 5 features in this order:
    # ['exclamation_count', 'uppercase_ratio', 'word_count', 'lexicon_sentiment', 'language']
    features_array = np.array([[exclamation_count, u_ratio, word_count, lexicon_sentiment, req.language]])
    x_numeric = scaler.transform(features_array)
    
    # 5. Combine Matrix
    x_final = hstack([x_tfidf, x_numeric]).tocsr()
    
    # 6. Predict
    prediction = model.predict(x_final)[0]
    
    # 7. Calculate Probability (Confidence)
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(x_final)[0]
        prob_score = proba[prediction]
    else:
        # Fallback if probability isn't supported
        prob_score = 1.0

    sentiment_label = "Positive" if prediction == 1 else "Negative"
    
    return {
        "prediction": int(prediction),
        "sentiment": sentiment_label,
        "confidence": round(float(prob_score), 4),
        "language": "English" if req.language == 0 else "Hindi"
    }

# ─── BERT endpoint ───────────────────────────────────────────────────────────
# Loaded lazily on first call so the ML startup stays fast.
_bert_model = None

def _get_bert():
    """Load BERT pipeline once and cache in module global."""
    global _bert_model
    if _bert_model is None:
        try:
            from transformers import pipeline as hf_pipeline
            print("Loading BERT model (first call — this may take a moment)...")
            _bert_model = hf_pipeline(
                "sentiment-analysis",
                model="nlptown/bert-base-multilingual-uncased-sentiment",
                truncation=True,
                max_length=512,
            )
            print("BERT model loaded successfully.")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to load BERT model: {e}")
    return _bert_model

class BertRequest(BaseModel):
    text: str

@app.post("/predict_bert")
def predict_bert(req: BertRequest):
    """BERT-based sentiment endpoint — independent of the Classical ML pipeline."""
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")

    bert = _get_bert()

    t0 = time.perf_counter()
    result = bert(text)[0]
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    # nlptown model returns labels like "4 stars" → map to binary
    stars = int(result["label"].split()[0])
    sentiment_label = "Positive" if stars >= 4 else "Negative"
    confidence = round(float(result["score"]), 4)

    return {
        "sentiment": sentiment_label,
        "confidence": confidence,
        "bert_label": result["label"],   # raw star rating for transparency
        "latency_ms": latency_ms,
        "model": "BERT (nlptown/bert-base-multilingual-uncased-sentiment)",
    }
