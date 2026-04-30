# Midterm Project Report (Template)

Name(s):
Course: AI 100
Date:

## 1. Problem definition and dataset curation (25 pts)

1.1 Problem statement
- Goal: Detect whether an SMS message is spam or ham (legitimate).

1.2 Why this problem matters
- Brief real-world motivation.

1.3 Dataset source and description
- Source: UCI SMS Spam Collection (cite it)
- Size: 5,574 messages, labels: ham/spam
- Provide class balance (counts and %).
- Provide example messages (2 spam, 2 ham).

1.4 Data cleaning and preprocessing
- Cleaning steps (lowercasing, whitespace cleanup).
- Tokenization approach.
- Train/val/test split ratio (80/10/10) and why.
- Any leakage prevention (vocab built on train only).

## 2. Deep learning model(s) (25 pts)

2.1 Model architecture
- Embedding layer (dim=128)
- BiLSTM (hidden=128)
- Dropout
- Linear output (1 logit)
- Loss: BCEWithLogitsLoss

2.2 Training setup
- Optimizer: Adam
- Learning rate, batch size, epochs, early stopping
- Hardware used (CPU/GPU)

2.3 Baseline (optional but recommended)
- A simple non-deep baseline (e.g., TF-IDF + Logistic Regression) and comparison.

## 3. Results and presentation (25 pts)

3.1 Metrics
- Accuracy, Precision, Recall, F1 on the test set.

3.2 Confusion matrix
- Include matrix and interpret it (false positives/false negatives).

3.3 Training curves (recommended)
- Train/val loss by epoch.
- Mention overfitting/underfitting observations.

3.4 Error analysis (recommended)
- 5 misclassified examples and a short reason why.

## 4. Lessons & experience (25 pts)

- What worked well
- What did not work / challenges
- What you would change next (better tokenization, pretrained embeddings, transformer, more data, etc.)

## Appendix (optional)
- Hyperparameters table
- Commands to reproduce
