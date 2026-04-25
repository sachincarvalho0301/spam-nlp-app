import numpy as np

def get_top_features(vectorizer, model, text, top_n=5):
    # Get feature names
    feature_names = np.array(vectorizer.get_feature_names_out())

    # Convert text to vector
    vec = vectorizer.transform([text])

    # Get model coefficients
    coefs = model.coef_[0]

    # Multiply TF-IDF values with coefficients
    scores = vec.toarray()[0] * coefs

    # Get top contributing words
    top_indices = np.argsort(scores)[-top_n:]

    return feature_names[top_indices]