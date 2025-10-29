import os
import pandas as pd
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Construir la ruta absoluta al dataset
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "train.csv")

print(f"📂 Cargando dataset desde: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)

# Seleccionar columnas
X = df[['Pclass', 'Sex', 'Age', 'Fare']]
X['Age'].fillna(X['Age'].median(), inplace=True)
X = pd.get_dummies(X, drop_first=True)

y = df['Survived']

# Entrenar modelo
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# Evaluar
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f" Exactitud del modelo: {accuracy:.4f}")

# Guardar modelo
MODEL_PATH = os.path.join(BASE_DIR, "titanic_model.pkl")
with open(MODEL_PATH, "wb") as f:
    pickle.dump(model, f)
print(f"💾 Modelo guardado en: {MODEL_PATH}")
