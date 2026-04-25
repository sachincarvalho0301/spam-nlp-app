import pandas as pd

df = pd.read_csv("spam.csv")

# Select correct columns
df = df[['text', 'spam']]

# Rename for consistency
df.columns = ['text', 'label']

print(df.head())
print(df['label'].value_counts())

from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(stop_words='english')

X = vectorizer.fit_transform(df['text'])
y = df['label']

print("Shape of X:", X.shape)

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Split data (IMPORTANT)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict
preds = model.predict(X_test)

# Evaluate
print("Accuracy:", accuracy_score(y_test, preds))


# from explain import get_top_features

# sample_text = "Win money now for free"

# print("Explanation:", get_top_features(vectorizer, model, sample_text))

import joblib

joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Model and vectorizer saved!")