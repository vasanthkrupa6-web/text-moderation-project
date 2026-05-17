import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score

from preprocessing import clean_text

data = pd.read_csv("datasets/data.csv")

data['cleaned'] = data['comment_text'].apply(clean_text)

X = data['cleaned']

y = data['toxic']

vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LogisticRegression()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))

sample = ["you are stupid"]

sample = vectorizer.transform(sample)

prediction = model.predict(sample)

if prediction[0] == 1:
    print("Toxic Comment")
else:
    print("Safe Comment")
    
import pickle

pickle.dump(model, open("models/model.pkl", "wb"))

pickle.dump(vectorizer, open("models/vectorizer.pkl", "wb"))

print("Model Saved Successfully")