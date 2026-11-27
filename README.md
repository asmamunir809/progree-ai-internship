# progree-ai-internship

**Name:** Asma Muneer
**Student ID:** B11/289

This repository contains my work for the Artificial Intelligence internship at Progree.

## Task 2: Multi-Class Text Sentiment Classifier

A Python model that classifies tweets into **negative, neutral and positive** sentiment.

### Method
1. **Preprocessing:** lowercase, remove links, mentions and punctuation, remove stop-words, lemmatization (NLTK)
2. **Features:** TF-IDF (5000 features, unigrams and bigrams)
3. **Model:** Logistic Regression (balanced class weights)
4. **Evaluation:** precision, recall, F1-score and confusion matrix

### Dataset
TweetEval (Sentiment), downloaded automatically using the Hugging Face `datasets` library.

### Results

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| negative | 0.50 | 0.67 | 0.57 |
| neutral | 0.68 | 0.59 | 0.63 |
| positive | 0.69 | 0.68 | 0.68 |

**Macro F1:** 0.6295  |  **Weighted F1:** 0.6389  |  **Accuracy:** 0.64

![Confusion Matrix](confusion_matrix.png)

### How to run
```
pip install datasets nltk scikit-learn pandas matplotlib
python sentiment_classifier.py
```

### Files
- `sentiment_classifier.py`: full code
- `confusion_matrix.png`: confusion matrix of the results
