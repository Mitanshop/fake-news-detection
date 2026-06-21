# Fake News Detection

A machine learning web app that predicts whether a news article is real or fake using Natural Language Processing.

## Project Overview

This project uses TF-IDF vectorization and a Logistic Regression classifier to analyze news text and classify it as:

- Real News
- Fake News

The project includes a simple Streamlit web interface where users can paste a news headline or article and receive an instant prediction.

## Features

- Clean text preprocessing
- TF-IDF feature extraction
- Machine learning classification model
- Streamlit web app for live prediction
- Confidence score for each prediction
- Sample dataset included for training and testing

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Streamlit
- Joblib

## Project Structure

```text
fake-news-detection/
├── app.py
├── train_model.py
├── sample_news.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## How To Run This Project

On Windows, you can double-click:

```text
run_app.bat
```

Or run manually:

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model

```bash
python train_model.py
```

This creates:

```text
model.pkl
vectorizer.pkl
```

### 3. Start the web app

```bash
streamlit run app.py
```

## Dataset

This project includes a small sample dataset in `sample_news.csv` for demonstration. For a stronger real-world project, you can replace it with a larger fake news dataset from Kaggle.

Expected dataset format:

```text
text,label
"News article text here",REAL
"Fake news article text here",FAKE
```

## Resume Description

**Fake News Detection Web App**  
Built a machine learning web application using Python, NLP, TF-IDF, Scikit-learn, and Streamlit to classify news articles as real or fake. Implemented text preprocessing, model training, prediction confidence scoring, and a user-friendly web interface.

## GitHub Upload Commands

```bash
git init
git add .
git commit -m "Initial commit - Fake News Detection project"
git branch -M main
git remote add origin https://github.com/Mitanshop/fake-news-detection.git
git push -u origin main
```

GitHub profile: https://github.com/Mitanshop
