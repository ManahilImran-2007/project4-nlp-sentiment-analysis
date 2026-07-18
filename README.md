# Project 4: NLP & Sentiment Analysis

Data Science Internship — DecodeLabs (2026)

## Overview
Built an NLP pipeline that classifies movie reviews as Positive or Negative using
TF-IDF vectorization and a Multinomial Naive Bayes classifier.

## Dataset
IMDB Dataset of 50,000 Movie Reviews (25k positive / 25k negative, balanced).
Source: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

## Pipeline
1. **Pre-processing**: HTML tag removal, lowercasing, tokenization (NLTK),
   custom stop-word filtering that preserves negations (e.g., "not", "never"),
   POS-tagged lemmatization (WordNetLemmatizer)
2. **Vectorization**: TF-IDF with unigrams + bigrams, max_features=10,000,
   min_df=2, stored as a sparse matrix
3. **Model**: Multinomial Naive Bayes with Laplace smoothing (alpha=1.0)
4. **Evaluation**: 80/20 stratified train/test split

## Results
- **Accuracy**: 86.79%
- **Precision/Recall/F1**: 0.87 across both classes (balanced performance)

## Key Engineering Decisions
- Excluded negation words from the stop-word list — default NLTK stop words
  strip "not", which flips sentiment meaning entirely
- Used POS-tagged lemmatization instead of stemming to preserve valid word forms
- Included bigrams to capture negated phrases like "not good" as a single feature

## Tech Stack
Python, pandas, NLTK, scikit-learn, matplotlib, seaborn
