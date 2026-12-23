# OIBSIP - Oasis Infobyte Internship Projects

All task submissions for the Oasis Infobyte Student Internship Program (SIP).

| Folder | Task | Tech |
|---|---|---|
| `DataScience-Task1-IrisFlowerClassification` | Iris Flower Classification | Python, scikit-learn, pandas, seaborn |
| `DataScience-Task2-UnemploymentAnalysis` | Unemployment Analysis with Python | Python, pandas, matplotlib, seaborn |
| `DataScience-Task4-EmailSpamDetection` | Email Spam Detection with Machine Learning | Python, scikit-learn, NLTK, TF-IDF |

Each folder contains the source code / notebook and a `README.md` explaining the project.

## Demo app (all projects in one place)
`demo_app.py` is a single Streamlit dashboard with a sidebar to switch between the Iris classifier,
the Unemployment analysis and the Spam detector.
```bash
pip install -r requirements.txt
streamlit run demo_app.py
```
Run it from this folder (next to the task folders). Each project page loads its dataset from its own folder.
