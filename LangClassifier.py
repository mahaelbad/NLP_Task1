import joblib

class LangClassifier:
    def __init__(self, model_path="language_classifier.pkl"):
        self.model = joblib.load(model_path)

    def predict(self, text):
        return self.model.predict([text])[0]