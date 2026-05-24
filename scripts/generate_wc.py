import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from sklearn.feature_extraction.text import CountVectorizer
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import os

df = pd.read_csv('data/raw/multilingual_sentiment.csv')

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

eng_stopwords = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_eng(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'\b\d+\b', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    tokens = word_tokenize(text)
    return ' '.join([lemmatizer.lemmatize(w) for w in tokens if w not in eng_stopwords])

# Only for english
df_eng = df[df['language'] == 0].copy()
df_eng['clean_text'] = df_eng['text'].apply(clean_eng)

plt.rcParams.update({'figure.max_open_warning': 0})

def generate_bigram_wordcloud(text_series):
    vectorizer = CountVectorizer(ngram_range=(2,2), max_features=100, stop_words='english')
    X = vectorizer.fit_transform(text_series)
    frequencies = dict(zip(vectorizer.get_feature_names_out(), X.sum(axis=0).A1))
    return WordCloud(width=800, height=400, background_color='white').generate_from_frequencies(frequencies)

df_eng_pos = df_eng[df_eng['sentiment']==1]['clean_text']
df_eng_neg = df_eng[df_eng['sentiment']==0]['clean_text']

print("Generating Bigram Word Clouds...")
wc_pos = generate_bigram_wordcloud(df_eng_pos)
wc_neg = generate_bigram_wordcloud(df_eng_neg)

fig, axes = plt.subplots(1, 2, figsize=(16, 4))
axes[0].imshow(wc_pos, interpolation='bilinear')
axes[0].axis('off')
axes[0].set_title('English Positive Reviews (Bigrams)')

axes[1].imshow(wc_neg, interpolation='bilinear')
axes[1].axis('off')
axes[1].set_title('English Negative Reviews (Bigrams)')

plt.tight_layout()
os.makedirs('results/plots', exist_ok=True)
plt.savefig('results/plots/wordcloud_bigrams.png', dpi=300, bbox_inches='tight')
print("Bigrams generated successfully and saved to results/plots/wordcloud_bigrams.png")
