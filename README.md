# Spam NLP Model Deployment with Explainability

## 📌 Overview

This project builds an end-to-end NLP system that:

* Classifies text as **spam or not spam**
* Provides **explanation (important words)**
* Exposes predictions via **FastAPI**
* Is fully deployed using **Docker**

---

## ⚙️ Setup Instructions

### 1. Build Docker Image

docker build -t nlp-app .

### 2. Run Container

docker run -p 8000:5000 nlp-app

---

## 🚀 API Usage

### Endpoint:

POST /predict

### Example Request:

{
"text": "Win money now!!!"
}

### Example Response:

{
"prediction": "spam",
"important_words": ["win", "money"]
}

---

## 🧠 Explainability

We use **TF-IDF + Logistic Regression**.

Explanation is generated using:

* Feature importance (top contributing words)

---

## 🧱 Project Structure

* model.py → training logic
* app.py → API layer
* explain.py → explainability logic

---

## 📊 Dataset

SMS Spam Classification dataset

---

## ✅ Output

* Model predicts spam/ham
* API returns prediction + explanation
* Dockerized deployment working
