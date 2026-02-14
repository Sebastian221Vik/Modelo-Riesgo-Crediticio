# MODELO DE RIESGO CREDITICIO

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.impute import SimpleImputer

# Cargar dataset
df = pd.read_csv("cs-training.csv")

# Limpieza de datos
# Eliminar columna índice innecesaria en este dataset
df = df.drop("Unnamed: 0", axis=1)

# Renombrar variable objetivo para mayor claridad
df = df.rename(columns={"SeriousDlqin2yrs": "default"})

# Mostrar proporcion de incumplimiento
print("Proporción de default:")
print(df["default"].value_counts(normalize=True))
print("\n")

# Rellenar valores faltantes en ingresos con la mediana
df["MonthlyIncome"] = df["MonthlyIncome"].fillna(df["MonthlyIncome"].median())

# Eliminar edades invalidas
df = df[df["age"] > 18]

# Separar variables
# Variables predictoras
X = df.drop("default", axis=1)
# Variable objetivo
y = df["default"]


# Division entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42
)


# Imputacion de valores faltantes
# Se aprende la media solo con entrenamiento
imputer = SimpleImputer(strategy="mean")
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)


# Escalado de variables
# Escalar despues de imputar
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# Entrenamiento del modelo
# Se usa class_weight="balanced" debido al desbalance de clases
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# Predicciones
# Predicción binaria (0 o 1)
y_pred = model.predict(X_test)

# Probabilidad de default (clase 1)
y_prob = model.predict_proba(X_test)[:, 1]


# Evaluación del modelo
print("Matriz de confusión:")
print(confusion_matrix(y_test, y_pred))
print("\n")

print("Reporte de clasificación:")
print(classification_report(y_test, y_pred))
print("\n")

print("ROC-AUC:", roc_auc_score(y_test, y_prob))
print("\n")

# Validación cruzada
cv_scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=5,
    scoring="roc_auc"
)

print("ROC-AUC promedio (CV):", cv_scores.mean())
print("\n")



# Interpretación de coeficientes
coef_df = pd.DataFrame({
    "Variable": X.columns,
    "Coeficiente": model.coef_[0]
})

print("Importancia de variables:")
print(coef_df.sort_values(by="Coeficiente", ascending=False))
print("\n")

# Ajuste personalizado de threshold
threshold = 0.3

y_pred_custom = np.where(y_prob > threshold, 1, 0)

print("Evaluación con threshold =", threshold)
print(confusion_matrix(y_test, y_pred_custom))
print("\n")
print(classification_report(y_test, y_pred_custom))
