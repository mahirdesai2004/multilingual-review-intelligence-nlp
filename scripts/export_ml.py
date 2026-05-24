import os
import pandas as pd
import warnings
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from scipy.sparse import hstack
from sklearn.linear_model import LogisticRegression
import joblib

warnings.filterwarnings('ignore')

DATA_PATH = 'data/raw/multilingual_sentiment.csv'
if not os.path.exists(DATA_PATH):
    print(f"Data absent at {DATA_PATH}. Ensure dataset is downloaded.")
    exit(1)

df = pd.read_csv(DATA_PATH)

df['exclamation_count'] = df['text'].astype(str).apply(lambda x: x.count('!'))
def upper_ratio(t):
    t = str(t)
    if not t: return 0.0
    u = sum(1 for c in t if c.isupper())
    return u / len(t)
df['uppercase_ratio'] = df['text'].apply(upper_ratio)

analyzer = SentimentIntensityAnalyzer()
def get_vader_score(text, lang_id):
    if lang_id == 0:  
        return analyzer.polarity_scores(str(text))['compound']
    else:
        return 0.0

df['lexicon_sentiment'] = df.apply(lambda x: get_vader_score(x['text'], x['language']), axis=1)

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

eng_stopwords = set(stopwords.words('english'))
hin_stopwords = {'की', 'है', 'और', 'से', 'में', 'का', 'को', 'पर', 'कि', 'एक', 'ने', 'यह', 'लिए', 'भी', 'इस', 'हो'}
lemmatizer = WordNetLemmatizer()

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

df['clean_text'] = df.apply(lambda x: preprocess_text(x['text'], x['language']), axis=1)
df['word_count'] = df['clean_text'].apply(lambda x: len(x.split()))
df['word_count'] = df['word_count'].replace(0, 1)

vectorizer = TfidfVectorizer(max_features=15000, ngram_range=(1,3), min_df=2, max_df=0.85, sublinear_tf=True)
X_tfidf = vectorizer.fit_transform(df['clean_text'])

num_cols = ['exclamation_count', 'uppercase_ratio', 'word_count', 'lexicon_sentiment', 'language']
scaler = MinMaxScaler()
X_numeric = scaler.fit_transform(df[num_cols])

X_final = hstack([X_tfidf, X_numeric]).tocsr()
y = df['sentiment'].values

model = LogisticRegression(class_weight='balanced', random_state=42, max_iter=2000)
model.fit(X_final, y)

os.makedirs('backend', exist_ok=True)
joblib.dump(model, 'backend/model.pkl')
joblib.dump(vectorizer, 'backend/tfidf.pkl')
joblib.dump(scaler, 'backend/scaler.pkl')

print("Export completed. Logistic Regression model, TfidfVectorizer, and MinMaxScaler saved to backend/ folder.")
