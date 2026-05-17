from fastapi import FastAPI

import pickle

app = FastAPI()

model = pickle.load(open("models/model.pkl", "rb"))

vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))

@app.get("/")
def home():

    return {"message": "AI Toxic Detector Running"}

@app.get("/predict")
def predict(text: str):

    text_vector = vectorizer.transform([text])

    prediction = model.predict(text_vector)

    if prediction[0] == 1:
        result = "Toxic"
    else:
        result = "Safe"

    return {"prediction": result}