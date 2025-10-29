import pandas as pd
from sklearn.preprocessing import LabelEncoder
import pickle

# Cargar dataset
df = pd.read_csv("train.csv")

# Encoder para Sex
encoder_sex = LabelEncoder()
encoder_sex.fit(df["Sex"])
with open("encoder_sex.pkl", "wb") as f:
    pickle.dump(encoder_sex, f)
print("encoder_sex.pkl creado.")

# Encoder para Embarked
encoder_embarked = LabelEncoder()
encoder_embarked.fit(df["Embarked"].fillna("S"))  # rellenar valores faltantes
with open("encoder_embarked.pkl", "wb") as f:
    pickle.dump(encoder_embarked, f)
print("encoder_embarked.pkl creado.")
