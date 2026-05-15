"""import pandas as pd

df = pd.read_csv("data/creditcard.csv")

print("Shape:", df.shape)
print(df.head())
print(df.columns)
print(df.info())

print(df["Class"].value_counts())
print(df["Class"].value_counts(normalize=True))


print(df.groupby("Class")["Amount"].describe().to_string())

print(df.groupby("Class").mean() )


print(df.isnull().sum())

fraud_ratio = df["Class"].mean()

print("Fraud ratio:", fraud_ratio)
print("Fraud percentage:", fraud_ratio * 100)


X = df.drop("Class", axis=1)
y = df["Class"]

print("X shape:", X.shape)
print("y shape:", y.shape)

from sklearn.model_selection import train_test_split


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred))


from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)

model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

print(classification_report(y_test, y_pred))


from xgboost import XGBClassifier
from sklearn.metrics import classification_report

model = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred)) 




from xgboost import XGBClassifier
from sklearn.metrics import classification_report

model = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    random_state=42,
    scale_pos_weight=577  
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred))


y_proba = model.predict_proba(X_test)[:, 1]

print(y_proba[:10])

threshold = 0.3  

y_pred_new = (y_proba > threshold).astype(int)

print(classification_report(y_test, y_pred_new))




from sklearn.metrics import precision_score, recall_score

thresholds = [0.3, 0.4, 0.5, 0.6]

for t in thresholds:
    y_pred_t = (y_proba > t).astype(int)

    precision = precision_score(y_test, y_pred_t)
    recall = recall_score(y_test, y_pred_t)

    print(f"Threshold: {t}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print("-" * 30)



import joblib


joblib.dump(model, "models/fraud_model.pkl")


joblib.dump(0.4, "models/threshold.pkl")

print("Model saved successfully")


import joblib
import numpy as np

# 
model = joblib.load("models/fraud_model.pkl")
threshold = joblib.load("models/threshold.pkl")


sample = np.array([X_test.iloc[0]])


proba = model.predict_proba(sample)[:, 1]


prediction = (proba > threshold).astype(int)

print("Probability:", proba)
print("Prediction:", prediction)



print(X_test.iloc[0].tolist())"""



import joblib
import numpy as np

model = joblib.load("models/fraud_model.pkl")
threshold = joblib.load("models/threshold.pkl")

sample = np.array([[0]*30])

proba = model.predict_proba(sample)[:, 1][0]
prediction = 1 if proba > threshold else 0

print("Demo Probability:", proba)
print("Demo Prediction:", prediction)