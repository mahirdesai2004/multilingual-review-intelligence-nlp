import json

notebook_path = "/Users/mahir/multilingual-review-intelligence-nlp/notebooks/review_sentiment.ipynb"

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Markdown Cell for Export
export_md_cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## 14. Export Models for Deployment\n",
        "Export the Logistic Regression model, TfidfVectorizer, and MinMaxScaler using `joblib` so that our FastAPI backend container can serve predictions directly."
    ]
}

# Code Cell for Export
export_code_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "import joblib\n",
        "import os\n",
        "\n",
        "# We select Logistic Regression since Voting Classifier hasn't been re-trained on an optimized ensemble\n",
        "final_model = fitted_models['Logistic Regression']\n",
        "\n",
        "if not os.path.exists('../backend'):\n",
        "    os.makedirs('../backend', exist_ok=True)\n",
        "    \n",
        "joblib.dump(final_model, \"../backend/model.pkl\")\n",
        "joblib.dump(vectorizer, \"../backend/tfidf.pkl\")\n",
        "joblib.dump(scaler, \"../backend/scaler.pkl\")\n",
        "\n",
        "print(\"Exported Logistic Regression model, vectorizer, and scaler to backend folder.\")\n"
    ]
}

# Markdown Cell for BERT
bert_md_cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "## 15. Multilingual Transformer (BERT) Fallback\n",
        "Without modifying our existing robust machine learning pipeline, we inject `nlptown/bert-base-multilingual-uncased-sentiment` via Hugging Face pipelines for context-rich, 5-star granularity inference on complex resumes or deeply nuanced reviews."
    ]
}

# Code Cell for BERT
bert_code_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "from transformers import pipeline\n",
        "\n",
        "bert_model = pipeline(\"sentiment-analysis\", model=\"nlptown/bert-base-multilingual-uncased-sentiment\")\n",
        "\n",
        "test_english = \"The product was slightly delayed, but the quality absolutely makes up for it! Very satisfied.\"\n",
        "test_hindi = \"उत्पाद में थोड़ी देरी हुई, लेकिन गुणवत्ता निश्चित रूप से इसकी भरपाई करती है! बहुत संतुष्ट।\"\n",
        "\n",
        "print(\"BERT English Prediction:\", bert_model(test_english))\n",
        "print(\"BERT Hindi Prediction:\", bert_model(test_hindi))\n"
    ]
}

nb['cells'].extend([export_md_cell, export_code_cell, bert_md_cell, bert_code_cell])

with open(notebook_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)
    
print("Successfully appended cells to notebook.")
