import pandas as pd

df = pd.read_csv("data/creditcard.csv")


X = df.drop("Class", axis=1)
y = df["Class"]

feature_columns = X.columns.tolist()
print(feature_columns)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


from xgboost import XGBClassifier

model = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    random_state=42,
    scale_pos_weight=577
)

model.fit(X_train, y_train)


import joblib

joblib.dump(model, "models/fraud_model.pkl")
joblib.dump(0.4, "models/threshold.pkl")
joblib.dump(feature_columns, "models/features.pkl")

print("Model saved successfully")