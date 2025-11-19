import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Ensure resources are downloaded (for cloud deployment compatibility)
nltk.download('stopwords')

# --- Helper Function for Cleaning (Must match training logic) ---
def preprocessing(text):
    ps = PorterStemmer()
    review = re.sub('[^a-zA-Z]', ' ', text)
    review = review.lower()
    review = review.split()
    all_stopwords = stopwords.words('english')
    review = [ps.stem(word) for word in review if not word in set(all_stopwords)]
    return ' '.join(review)

# --- Load Model ---
try:
    with open('news_classifier_model.pkl', 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    st.error("Model not found! Please run 'train_model.py' first.")
    st.stop()

# --- UI Layout ---
st.set_page_config(page_title="Fake News Detector", page_icon="📰")

st.title("🕵️‍♂️ Fake News Classifier")
st.markdown("""
This app uses **Natural Language Processing (NLP)** and **Logistic Regression** to detect if a news article is likely Real or Fake.
""")

# Input Section
news_text = st.text_area("Paste the news article text here:", height=200)

if st.button("Analyze Veracity"):
    if not news_text:
        st.warning("Please enter some text to analyze.")
    else:
        # 1. Preprocess input
        cleaned_text = preprocessing(news_text)
        
        # 2. Predict (The pipeline handles vectorization automatically)
        prediction = model.predict([cleaned_text])[0]
        probability = model.predict_proba([cleaned_text])
        
        # 3. Display Results
        st.divider()
        col1, col2 = st.columns(2)
        
        with col1:
            if prediction == 'FAKE':
                st.error(f"## Prediction: FAKE")
                st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/5/5f/Red_X.svg/1024px-Red_X.svg.png", width=100)
            else:
                st.success(f"## Prediction: REAL")
                st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/b/bd/Checkmark_green.svg/1200px-Checkmark_green.svg.png", width=100)

        with col2:
            st.write("### Confidence Scores")
            # Probability of Fake vs Real
            classes = model.classes_
            fake_index = list(classes).index('FAKE')
            real_index = list(classes).index('REAL')
            
            fake_prob = probability[0][fake_index]
            real_prob = probability[0][real_index]
            
            st.progress(int(real_prob * 100))
            st.caption(f"Real Probability: {real_prob:.2%}")
            
            st.progress(int(fake_prob * 100))
            st.caption(f"Fake Probability: {fake_prob:.2%}")

# Sidebar Info
st.sidebar.header("How it works")
st.sidebar.info(
    "1. **Text Cleaning**: Removes noise (symbols, stopwords).\n"
    "2. **Vectorization**: Converts text to TF-IDF numbers.\n"
    "3. **Classification**: Logistic Regression calculates the likelihood."
)