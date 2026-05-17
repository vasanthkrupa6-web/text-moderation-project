import pandas as pd

from preprocessing import clean_text

data = pd.read_csv("datasets/data.csv")

data['cleaned'] = data['comment_text'].apply(clean_text)

print(data[['comment_text', 'cleaned']].head())