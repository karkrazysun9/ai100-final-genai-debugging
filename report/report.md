# Midterm Project Report — SMS Spam Detection (Deep Learning)

Name: Suryasri Shanmukha Aketi
Course: AI 100
Date: March 1, 2026

## 1. Problem definition and dataset curation (25 pts)

### 1.1 Problem statement
Goal: Build a binary classifier that predicts whether an SMS message is:
- ham (legitimate), or
- spam (unwanted/promotional/scam)

Input: SMS text
Output: spam probability / label

### 1.2 Why this problem matters
SMS spam can include scams/phishing and causes real harm (lost time, security risk, financial risk). A classifier can automatically filter spam and improve user safety and experience.

### 1.3 Dataset source and description
Dataset: UCI “SMS Spam Collection” dataset (ham/spam labeled SMS messages).

Source URL (direct download):
https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip

Dataset size and balance:
- Total: 5,574 messages
- ham: 4,827 (86.60%)
- spam: 747 (13.40%)

Example messages (from the dataset):
- ham example 1: Go until jurong point, crazy.. Available only in bugis n great world la e buffet... Cine there got amore wat...
- ham example 2: Ok lar... Joking wif u oni...
- spam example 1: Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry question(std txt rate)T&C's apply 08452810075over18's
- spam example 2: FreeMsg Hey there darling it's been 3 week's now and no word back! I'd like some fun you up for it still? Tb ok! XxX std chgs to send, £1.50 to rcv

### 1.4 Data cleaning and preprocessing
Steps used:
- Lowercased the text.
- Tokenized using a simple regex tokenizer that keeps alphanumeric tokens and apostrophes.
- Built the vocabulary using only the training set (prevents leakage).
- Converted each message into a fixed-length sequence of token IDs (max_len=64) with padding.

Split:
- Train/Validation/Test = 80% / 10% / 10% (stratified by label).

Robustness fix:
- Some SMS entries can become empty after tokenization (e.g., only punctuation). Packed sequences require length > 0, so empty-token messages are replaced with a single UNK token to avoid runtime errors.

## 2. Deep learning model(s) (25 pts)

### 2.1 Model architecture
Model: Bidirectional LSTM spam classifier.

Architecture:
- Embedding layer: embedding_dim = 128
- BiLSTM: hidden_dim = 128, bidirectional = True
- Dropout: 0.3
- Linear output layer: maps final BiLSTM representation to 1 logit

Output + loss:
- Output is 1 logit (spam score).
- Loss: BCEWithLogitsLoss (binary classification).

### 2.2 Training setup
Hyperparameters:
- Optimizer: Adam
- Learning rate: 1e-3
- Batch size: 64
- Epochs requested: 10
- Early stopping: patience=3, monitored on validation F1
- Gradient clipping: max_norm = 1.0
- Vocab settings: min_freq = 2, max_vocab_size = 20,000
- Max sequence length: 64

Hardware:
- Trained on CPU.

## 3. Results and presentation (25 pts)

### 3.1 Final test metrics
Test metrics:
- Accuracy: 0.989247311827957
- Precision: 0.9726027397260274
- Recall: 0.9466666666666667
- F1: 0.9594594594594594

Interpretation:
- Precision is high, meaning few legitimate texts are incorrectly flagged as spam.
- Recall is high, meaning most spam messages are successfully detected.

### 3.2 Confusion matrix
Confusion matrix (rows = true label, columns = predicted label):

|            | pred_ham | pred_spam |
|------------|----------|-----------|
| true_ham   | 481      | 2         |
| true_spam  | 4        | 71        |

Interpretation:
- False positives = 2 (ham predicted as spam).
- False negatives = 4 (spam predicted as ham).
- Both error types are low; the model performs strongly on this dataset.

### 3.3 Training behavior (loss/validation metrics)
Training summary (from the run output):

Epoch 1: train_loss=0.3149, val_loss=0.1312, val_f1=0.8636
Epoch 2: train_loss=0.0855, val_loss=0.0565, val_f1=0.9275
Epoch 3: train_loss=0.0366, val_loss=0.0541, val_f1=0.9504 (best)
Epoch 4: train_loss=0.0169, val_loss=0.0468, val_f1=0.9252
Epoch 5: train_loss=0.0091, val_loss=0.0631, val_f1=0.9362
Epoch 6: train_loss=0.0051, val_loss=0.0635, val_f1=0.9315
Early stopping triggered after epoch 6.

Observation:
- Training loss decreased steadily.
- Validation F1 peaked around epoch 3 and then fluctuated slightly, suggesting mild overfitting after the best epoch; early stopping prevented unnecessary extra training.

### 3.4 Error analysis (brief)
Likely causes of remaining errors:
- Very short texts with ambiguous wording.
- Spam written in a conversational tone without typical spam keywords.
- Legitimate messages containing promotional-like words (e.g., “free”, “win”) that resemble spam.

## 4. Lessons & experience (25 pts)

What worked well:
- A BiLSTM is a strong baseline for sequence text classification and performed very well on this dataset.
- Using validation F1 for early stopping helped avoid unnecessary extra training.
- Packed sequences handled variable message lengths efficiently.

Challenges:
- Tokenization edge cases (messages turning into zero tokens) caused a runtime crash and required a fix.
- Class imbalance (spam is the minority) makes accuracy alone misleading; precision/recall/F1 were necessary for proper evaluation.

What I would do next:
- Improve preprocessing (explicit handling of URLs, phone numbers, emojis).
- Try pretrained embeddings or a transformer-based model for comparison.
- Tune the decision threshold to trade precision vs recall depending on spam-filter goals.

## Reproducibility (commands)
From the repository root:

1. Environment setup:
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt

2. Download dataset:
   python -m src.download_data

3. Train:
   python -m src.train --epochs 10

4. Evaluate:
   python -m src.evaluate
