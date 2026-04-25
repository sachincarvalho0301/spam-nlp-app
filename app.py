from fastapi import FastAPI
import joblib
from explain import get_top_features

# Initialize app
app = FastAPI()

# Load model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")


@app.get("/")
def home():
    return {"message": "Spam Classifier API is running"}


@app.post("/predict")
def predict(text: str):
    # Convert text
    vec = vectorizer.transform([text])

    # Predict
    pred = model.predict(vec)[0]

    # Explain
    explanation = get_top_features(vectorizer, model, text)

    return {
        "prediction": "spam" if pred == 1 else "ham",
        "important_words": explanation.tolist()
    }