import os
import streamlit as st
import pandas as pd
from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# 🚫 Disable TensorFlow / Keras (fixes Keras 3 issue)
os.environ["TRANSFORMERS_NO_TF"] = "1"

@st.cache_resource
def load_model(model_name):
    """Load and cache the sentiment analysis model using PyTorch only."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)

        classifier = pipeline(
            "sentiment-analysis",
            model=model,
            tokenizer=tokenizer,
            return_all_scores=True,
            framework="pt"  # ✅ Force PyTorch backend
        )
        return classifier

    except Exception as e:
        st.error(f"Error loading model {model_name}: {str(e)}")
        return None


def analyze_sentiment(text, classifier):
    """Analyze sentiment of the given text."""
    if not text.strip():
        return None
    try:
        result = classifier(text)
        return result[0]   # list of sentiment scores
    except Exception as e:
        st.error(f"Error analyzing sentiment: {str(e)}")
        return None


def get_sentiment_emoji(label):
    """Map sentiment labels to emojis."""
    emoji_map = {
        'POSITIVE': '😊',
        'NEGATIVE': '😞',
        'NEUTRAL': '😐',
    }
    return emoji_map.get(label.upper(), '🤔')


def display_single_result(results, text_input=None):
    """Display sentiment analysis results with metrics and table."""
    if not results:
        return

    st.subheader("Analysis Results")

    # Sentiment with highest confidence
    best_result = max(results, key=lambda x: x['score'])

    # Metrics display
    col1, col2 = st.columns(2)
    with col1:
        st.metric(
            "Predicted Sentiment",
            f"{get_sentiment_emoji(best_result['label'])} {best_result['label']}",
            f"{best_result['score']:.2%}"
        )

    with col2:
        st.metric("Confidence Score", f"{best_result['score']:.2%}")

    # Detailed scores table
    st.subheader("Detailed Scores")

    df = pd.DataFrame(results)
    df['Confidence'] = df['score'].apply(lambda x: f"{x:.2%}")
    df[''] = df['label'].apply(get_sentiment_emoji)
    df['Sentiment'] = df['label']

    df = df[['', 'Sentiment', 'Confidence']]

    st.dataframe(df, use_container_width=True, hide_index=True)