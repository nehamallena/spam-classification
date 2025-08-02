import streamlit as st
import joblib
import re

# Load trained model and vectorizer
try:
    model = joblib.load("spam_model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
except FileNotFoundError:
    st.error("❌ Model files not found! Make sure 'spam_model.pkl' and 'vectorizer.pkl' are in the same folder as this script.")
    st.stop()

# Function to clean the text input
def clean_text(text):
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)
    text = text.lower()
    return text

# Streamlit UI
st.set_page_config(page_title="Spam Classifier", page_icon="📬", layout="centered")

st.title("📬 Email Spam Classifier")
st.write("Enter a message to check if it's spam or not using our trained ML model 🤖.")

# Textbox for user input
message = st.text_area("📝 Type your message here:")

if st.button("🔍 Check Spam"):
    if not message.strip():
        st.warning("⚠️ Please enter a message first.")
    else:
        cleaned = clean_text(message)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]

        if prediction == 1:
            st.error("🚫 This message is **SPAM**. Beware!")
        else:
            st.success("✅ This message is **NOT SPAM**. All good!")

