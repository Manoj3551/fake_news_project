# Fake News Classification System 📰

A Machine Learning application that classifies news articles as **Real** or **Fake** using Natural Language Processing (NLP).

## 🚀 Features
- **Preprocessing Pipeline**: Automated text cleaning (Stemming, Stopword removal).
- **TF-IDF Vectorization**: Converts text data into numerical format.
- **Logistic Regression**: Highly interpretable classification model.
- **Streamlit UI**: User-friendly web interface for real-time testing.

## 🛠️ Tech Stack
- **Python 3.9+**
- **Scikit-Learn** (Model & Pipeline)
- **NLTK** (Text processing)
- **Pandas** (Data manipulation)
- **Streamlit** (Frontend)

## 📂 Project Structure
├── app.py                # Streamlit Interface
├── train_model.py        # Training script
├── news_classifier_model.pkl # Saved Model (Generated after training)
└── README.md             # Documentation

## ⚡ How to Run

streamlit run app.py 