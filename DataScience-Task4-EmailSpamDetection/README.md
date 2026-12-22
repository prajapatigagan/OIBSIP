# Email / SMS Spam Detection with Machine Learning

**Oasis Infobyte Internship (OIBSIP) - Task: Email Spam Detection**

An NLP classifier that separates **spam** from legitimate (**ham**) messages using TF-IDF features and
machine learning models.

## Tech Stack
Python, pandas, scikit-learn (TF-IDF, Naive Bayes, Logistic Regression, SVM), NLTK, WordCloud, Jupyter Notebook, Streamlit

## Dataset
SMS Spam Collection (UCI Machine Learning Repository): 5,572 messages, 403 duplicates removed, leaving 5,169
(about 12.6% spam). Included as `SMSSpamCollection.tsv`.

## What the notebook covers
- Data loading and class distribution check (counts and percentage)
- Text preprocessing: lowercase, URL/number tokens, punctuation removal, stopword removal, stemming
- TF-IDF feature extraction (with an explanation of what TF-IDF measures)
- Stratified 80/20 train/test split (TF-IDF fitted on training data only)
- 3 classifiers: Multinomial Naive Bayes, Logistic Regression, Linear SVM
- Evaluation: accuracy, precision, recall, F1-score, confusion matrix
- Discussion: why recall matters for spam detection (and why precision still matters)
- Error analysis, WordClouds (bonus), top spam-indicating words, predictions on new messages

## Results (test set, 1,034 messages, spam = positive class)
| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| **Linear SVM** | 98.55% | 97.54% | 90.84% | 94.07% |
| Logistic Regression | 97.97% | 97.41% | 86.26% | 91.50% |
| Multinomial Naive Bayes | 97.97% | 100.00% | 83.97% | 91.29% |

**Best model: Linear SVM** (highest F1 and recall). Naive Bayes never flagged a genuine message (100% precision)
but let more spam through.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook Email_Spam_Detection.ipynb      # run all cells
streamlit run app.py                              # optional web app
```

## Files
- `Email_Spam_Detection.ipynb` - complete, commented notebook with outputs
- `app.py` - Streamlit web app (optional): check a message with a "why this result" explanation, batch check with CSV download, model comparison with confusion matrix, dataset overview
- `SMSSpamCollection.tsv` - dataset
- `requirements.txt` - dependencies
- `README.md` - this file

## Limitations
The data is English SMS from the 2000s, not modern email, and results come from a single train/test split.