import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
import seaborn as sns

# -------------------------------
# 1. Load Dataset
# -------------------------------
df = pd.read_csv("E://foordeliver//aids//Project//DS tasks//bank-additional//bank-additional-full tk-3.csv", sep=';')
print("Dataset Loaded Successfully!")
print(df.head())

# -------------------------------
# 2. Basic Cleaning
# -------------------------------
print("\nMissing values per column:")
print(df.isnull().sum())

# This dataset has no missing values but if needed:
df = df.dropna()

# -------------------------------
# 3. Encode Categorical Features
# -------------------------------
cat_cols = df.select_dtypes(include=['object']).columns

label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# -------------------------------
# 4. Train-Test Split
# -------------------------------
X = df.drop("y", axis=1)
y = df["y"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# 5. Model Training
# -------------------------------
model = DecisionTreeClassifier(
    criterion="gini", 
    max_depth=6,
    random_state=42
)

model.fit(X_train, y_train)

# -------------------------------
# 6. Model Evaluation
# -------------------------------
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# -------------------------------
# 7. Feature Importance Plot
# -------------------------------
plt.figure(figsize=(12, 6))
feat_importance = pd.Series(model.feature_importances_, index=X.columns)
feat_importance.nlargest(10).plot(kind='bar')
plt.title("Top 10 Important Features")
plt.ylabel("Importance Score")
plt.show()
