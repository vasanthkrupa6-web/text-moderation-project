import pandas as pd

data = pd.read_csv("datasets/data.csv")

data.dropna(inplace=True)

print(data.isnull().sum())