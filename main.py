from LangClassifier import LangClassifier
from ArabicText import ArabicTextClassifier
from EnglishText import EnglishTextClassifier

def main():

    # load models
    lang_model = LangClassifier()
    ar_model = ArabicTextClassifier()
    en_model = EnglishTextClassifier()

    while True:
        text = input("\nEnter text (or type 'exit'): ")
        text = text.strip()

        if text.lower() == "exit":
            break

        # Step 1: detect language
        lang = lang_model.predict(text)

        # Step 2: route to correct classifier
        if lang == "Arabic":
            label = ar_model.predict(text)
        elif lang not in ["Arabic", "English"]:
            print("Unsupported language")
        else:
            label = en_model.predict(text)

        # Step 3: output
        print("\n======================")
        print("Language:", lang)
        print("Predicted Class:", label)
        print("======================\n")


if __name__ == "__main__":
    main()