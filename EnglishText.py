import joblib

class EnglishTextClassifier:
    def __init__(self, model_path="english_model.pkl"):
        self.model = joblib.load(model_path)

        self.label_map = {
            0: "negative",
            1: "normal",
            2: "positive"
        }

    def predict(self, text):
        pred = self.model.predict([text])[0]
        return self.label_map.get(pred, pred)