<div align="center">
  <h1>🌍 Multilingual Sentiment Analysis for Indian E-Commerce</h1>
  <p><i>Classical NLP & Transformer-Based Pipeline for English & Hindi Product Reviews</i></p>

  [![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
  [![Scikit-Learn](https://img.shields.io/badge/scikit--learn-0.24+-orange.svg)](https://scikit-learn.org/)
  [![Transformers](https://img.shields.io/badge/Transformers-HuggingFace-yellow.svg)](https://huggingface.co/)
  [![FastAPI](https://img.shields.io/badge/FastAPI-0.68+-00a67d.svg)](https://fastapi.tiangolo.com/)
  [![React](https://img.shields.io/badge/React-18+-61dafb.svg)](https://reactjs.org/)
  [![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
</div>

---

## 📖 Overview

The rapid growth of e-commerce in India has led to a massive influx of multilingual product reviews, frequently containing code-mixed text like **Hinglish**. Manually processing such large-scale feedback is impractical, necessitating an automated, language-aware sentiment classification system.

This project delivers a highly efficient and scalable binary sentiment classification system capable of analyzing **English and Hindi reviews**. It incorporates a dual-branch architecture:
1. **Classical Machine Learning Pipeline**: Utilizing heavily engineered TF-IDF and structural metadata matrices for fast, high-accuracy inference.
2. **Deep Learning Pipeline**: A fine-tuned **multilingual BERT** transformer model for rich contextual and semantic understanding.

---

## ✨ Key Features & Architecture

- **Robust Preprocessing Pipeline**: Cleans multilingual text, preserves Devanagari script, filters anomalies (e.g., >300 words), and handles cross-lingual stopword removal.
- **Advanced Feature Engineering**: 
  - **TF-IDF Vectorization** (12,000 features, unigrams & bigrams)
  - **Handcrafted Statistical Features** (Text length, exclamation count, uppercase ratio, average word length, unique word ratio)
- **Model Diversity**: Evaluated Logistic Regression, Support Vector Machines (SGD), Random Forests, and Pre-trained BERT.
- **High-Performance Inference**: Classical models achieve near-instantaneous inference while retaining deep semantic classification parity with expensive transformer models.

### ⚙️ System Pipeline

```mermaid
graph TD;
    A[Raw Datasets] --> B[Data Cleaning & Preprocessing];
    B --> C[Length Filtering & Balancing];
    C --> D{Final Dataset 62,696 Reviews};
    D --> E[Feature Extraction];
    D --> F[BERT Pipeline];
    E --> G[TF-IDF N-Grams];
    E --> H[Statistical Metadata];
    G --> I[Sparse Matrix Combination];
    H --> I;
    I --> J[Classical ML Models];
    J --> K[Logistic Regression, SVM, Random Forest];
    F --> L[Tokenization];
    L --> M[Fine-Tuning BERT];
    K --> N((Evaluation));
    M --> N;
```

---

## 📊 Experimental Results

Our robustly engineered feature matrix allows classical algorithms to exceptionally separate the high-dimensional sentiment space.

| Model | Accuracy | Precision | Recall | F1 Score |
| :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | **92.6%** | **0.93** | **0.93** | **0.93** |
| Random Forest | 92.2% | 0.92 | 0.92 | 0.92 |
| BERT (Transformer) | 87.6% | 0.88 | 0.88 | 0.88 |
| SVM (SGDClassifier) | 82.9% | 0.85 | 0.83 | 0.83 |

**Observation:** While **BERT** effectively captures deep semantic meanings, **Logistic Regression** combined with highly engineered TF-IDF & metadata demonstrates faster inference and slightly superior accuracy, making it highly optimal for large-scale, real-time deployment.

*(Note: ROC Area Under Curve (AUC) for Logistic Regression is an exceptional 0.98)*

---

## 📁 Repository Structure

```text
multilingual-review-intelligence-nlp/
├── backend/                  # FastAPI inference server & exported models
├── frontend/                 # React UI for sentiment testing
├── data/
│   ├── raw/                  # Source datasets
│   └── processed/            # Final cleaned & balanced datasets
├── notebooks/                # Jupyter Notebooks (review_sentiment.ipynb)
├── models/                   # Pickled pipeline, LR, and TF-IDF artifacts
├── scripts/                  # Python helper & generation scripts
├── results/
│   ├── plots/                # ROC curves, confusion matrices, EDA visuals
│   └── tables/               # Model performance logs
└── README.md                 # Project documentation
```

---

## 🚀 Quickstart

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```
2. **Explore the Notebooks**
   Fire up the Jupyter environment to view the end-to-end data processing and model evaluation workflow.
   ```bash
   jupyter notebook notebooks/review_sentiment.ipynb
   ```
3. **Launch the API Backend**
   ```bash
   cd backend
   uvicorn main:app --reload
   ```

---

## 💼 ATS-Friendly Resume Points

*(For Data Science & NLP Engineering Roles)*

* **Designed and developed an end-to-end multilingual sentiment analysis pipeline**, effectively processing over 62,000 mixed-script (English/Hindi) e-commerce reviews using Python, Scikit-Learn, and NLTK.
* **Engineered high-dimensional feature matrices**, combining 12,000 TF-IDF n-grams with 5 handcrafted statistical metadata features to capture deep lexical and structural sentiment signals.
* **Trained and evaluated diverse machine learning models** (Logistic Regression, Random Forest, SVM) alongside **fine-tuned Transformer architectures (Multilingual BERT)**, utilizing cross-validation for robust performance metrics.
* **Achieved state-of-the-art predictive performance**, yielding a 92.6% accuracy and 0.98 ROC-AUC with an optimized Logistic Regression classifier, outperforming deep learning baselines in inference latency.
* **Architected a production-ready dual-branch inference system**, separating highly efficient classical ML pipelines from deep contextual Transformer models for scalable, real-time deployment.

---
<p align="center">Built by <b>Mahir Desai</b> & <b>Rudransh Agarwal</b></p>
