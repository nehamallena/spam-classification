import streamlit as st
import joblib
import re

# Load trained model and vectorizer
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Function to clean the text input
def clean_text(text):
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)
    text = text.lower()
    return text

# ---------- Streamlit App Starts Here ----------
st.set_page_config(page_title="Spam Classifier 🤖", page_icon="📨", layout="centered")

# Apply custom CSS
st.markdown("""
    <style>
        .main {
            background-color: #f5f7fa;
        }
        .title {
            font-size: 42px;
            color: #1f77b4;
            text-align: center;
        }
        .subtext {
            text-align: center;
            color: #4d4d4d;
            margin-bottom: 30px;
        }
        .stTextArea textarea {
            font-size: 18px;
            padding: 15px;
        }
        .stButton>button {
            background-color: #0099ff;
            color: white;
            font-size: 18px;
            border-radius: 8px;
            padding: 10px 20px;
        }
        .stButton>button:hover {
            background-color: #007acc;
        }
    </style>
""", unsafe_allow_html=True)

# Title and subtitle
st.markdown('<div class="title">📬 Email Spam Classifier</div>', unsafe_allow_html=True)
st.markdown('<div class="subtext">Enter a message to check if it’s SPAM or legit 🕵️‍♀️</div>', unsafe_allow_html=True)

# Text Input
user_input = st.text_area("✍️ Enter your message below:", height=150)

# Prediction button
if st.button("🔍 Classify Message"):
    if user_input.strip() == "":
        st.warning("🚨 Please enter a message to classify.")
    else:
        clean = clean_text(user_input)
        vect = vectorizer.transform([clean])
        prediction = model.predict(vect)[0]

        if prediction == 1:
            st.error("🚫 This message is **SPAM**.\nBe cautious ⚠️")
        else:
            st.success("✅ This message is **NOT SPAM**.\nLooks safe! 👍")
