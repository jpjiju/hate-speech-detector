import streamlit as st
import pickle
import re
import string
import nltk
from nltk.corpus import stopwords

nltk.download("stopwords")

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

stopword = set(stopwords.words("english"))
stemmer = nltk.SnowballStemmer("english")

def clean(text):
    text = str(text).lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', '', text)
    text = re.sub(r'\w*\d\w*', '', text)
    
    text = [word for word in text.split() if word not in stopword]
    text = [stemmer.stem(word) for word in text]
    
    return " ".join(text)

# UI
st.title("💬 AI Hate Speech Detector")

text = st.text_area("Enter your text:")

if st.button("Analyze"):
    if text.strip() != "":
        cleaned = clean(text)
        vector = vectorizer.transform([cleaned])
        prediction = model.predict(vector)[0]

        if prediction == "Hate speech":
            st.error("🚫 Hate Speech Detected")
        elif prediction == "Offensive language":
            st.warning("⚠️ Offensive Language Detected")
        else:
            st.success("✅ No Hate Speech")
    else:
        st.info("Please enter some text")
        import pickle

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
