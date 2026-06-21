import re
from pathlib import Path

import joblib
import streamlit as st

from train_model import train_model


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@st.cache_resource
def load_prediction_assets():
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        train_model()

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


def predict_news(text: str):
    model, vectorizer = load_prediction_assets()
    cleaned = clean_text(text)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]

    confidence = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(vectorized)[0]
        confidence = max(probabilities) * 100

    return prediction, confidence


st.set_page_config(
    page_title="Fake News Detection",
    page_icon=":newspaper:",
    layout="centered",
)

st.title("Fake News Detection")
st.write("Enter a news headline or article text to check whether it looks real or fake.")

example_text = (
    "Government announces new education policy after cabinet approval"
)


def load_example_text():
    st.session_state["news_text"] = example_text


news_text = st.text_area(
    "News text",
    height=180,
    placeholder=example_text,
    key="news_text",
)

col1, col2 = st.columns([1, 1])

with col1:
    check_button = st.button("Check News", type="primary", use_container_width=True)

with col2:
    st.button("Use Example", on_click=load_example_text, use_container_width=True)

if check_button:
    if not news_text.strip():
        st.warning("Please enter some news text first.")
    else:
        prediction, confidence = predict_news(news_text)

        if prediction == "REAL":
            st.success("Prediction: Real News")
        else:
            st.error("Prediction: Fake News")

        if confidence is not None:
            st.metric("Confidence", f"{confidence:.2f}%")

st.caption("Note: This project uses a small sample dataset for demo purposes. Add a larger dataset for production-level accuracy.")
