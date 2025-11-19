import pandas as pd
import re
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Download NLTK stopwords
nltk.download('stopwords')

def load_data():
    """
    Loads dataset. 
    NOTE: For this code to run immediately, I am creating a dummy dataset.
    In a real scenario, uncomment the pd.read_csv line and point to your Kaggle dataset.
    """
    # Real usage:
    # df = pd.read_csv('news.csv') # Assuming columns are 'text' and 'label'
    
    # Dummy data for demonstration purposes
    data = {
        'text': [
            "The government is hiding aliens in the basement.",
            "President gives speech on economic growth and taxes.",
            "Scientists discover water on Mars surface.",
            "Drink bleach to cure all viruses instantly!",
            "Stock market reaches all time high today.",
            "Celebrity reveals they are actually a lizard person."
        ],
        'label': ['FAKE', 'REAL', 'REAL', 'FAKE', 'REAL', 'FAKE']
    }
    df = pd.DataFrame(data)
    print("Data loaded successfully (Dummy Data Used).")
    return df

def preprocessing(text):
    """
    Cleans text: removes non-letters, converts to lower case, 
    removes stopwords, and applies stemming.
    """
    ps = PorterStemmer()
    # 1. Remove non-alphabetic characters
    review = re.sub('[^a-zA-Z]', ' ', text)
    # 2. Lowercase
    review = review.lower()
    # 3. Split into words
    review = review.split()
    # 4. Remove stopwords and Stem
    all_stopwords = stopwords.words('english')
    review = [ps.stem(word) for word in review if not word in set(all_stopwords)]
    # 5. Join back to string
    return ' '.join(review)

def train():
    # 1. Load Data
    df = load_data()
    
    # 2. Apply Preprocessing
    print("Cleaning data...")
    df['clean_text'] = df['text'].apply(preprocessing)
    
    # 3. Split Data
    X = df['clean_text']
    y = df['label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Build Pipeline (The Advanced Approach)
    # Instead of vectorizing separately, we bundle it with the classifier.
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer()),
        ('clf', LogisticRegression())
    ])
    
    # 5. Train
    print("Training model...")
    pipeline.fit(X_train, y_train)
    
    # 6. Evaluate
    predictions = pipeline.predict(X_test)
    score = accuracy_score(y_test, predictions)
    print(f"Model Accuracy: {score*100:.2f}%")
    print("\nClassification Report:\n", classification_report(y_test, predictions))
    
    # 7. Save Model
    with open('news_classifier_model.pkl', 'wb') as f:
        pickle.dump(pipeline, f)
    print("Model saved as 'news_classifier_model.pkl'")

if __name__ == "__main__":
    train()