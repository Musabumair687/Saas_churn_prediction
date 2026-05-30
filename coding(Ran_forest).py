

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,roc_auc_score

# Load data
df = pd.read_csv("churn_data.csv")


# Fill missing values
df["region_category"] = df["region_category"].fillna(df["region_category"].mode()[0])
df["preferred_offer_types"] = df["preferred_offer_types"].fillna(df["preferred_offer_types"].mode()[0])
df["points_in_wallet"] = df["points_in_wallet"].fillna(df["points_in_wallet"].median())


# feature enginerinig 
df["joining_date"] = pd.to_datetime(df["joining_date"])   # as earlier we see it was an object we convert it in numeric
# we creat a strong feature for boosting our result
today = pd.to_datetime("today")
    
df["customer_tenure_days"] = (today - df["joining_date"]).dt.days

df["avg_frequency_login_days"] = pd.to_numeric(df["avg_frequency_login_days"], errors="coerce")

df["avg_frequency_login_days"] = df["avg_frequency_login_days"].fillna(
    df["avg_frequency_login_days"].median()
)


# Define features and target
X = df.drop(["churn","security_no","referral_id","joining_date","last_visit_time"], axis=1)   # features
y = df["churn"]                  # target

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=0.7, random_state=42, stratify=y
)

#print(df["churn"].value_counts())
import matplotlib.pyplot as plt

df.info()
df.describe()
df.isnull().sum()
df["churn"].value_counts()
df["churn"].value_counts(normalize=True)
df.nunique()
print(df["avg_frequency_login_days"].unique())


# Identify numeric and categorical features
num_features = X.select_dtypes(include=["int64", "float64"]).columns
cat_features = X.select_dtypes(include=["object"]).columns

# Pipelines
num_pipeline = Pipeline([
    ("scaler", StandardScaler())
])
cat_pipeline = Pipeline([
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_features),
    ("cat", cat_pipeline, cat_features)
])

# Model pipeline
from sklearn.ensemble import RandomForestClassifier

rf_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", RandomForestClassifier(n_estimators=200, random_state=42))
])

rf_pipeline.fit(X_train, y_train)

y_pred = rf_pipeline.predict(X_test)

# Evaluation
print(classification_report(y_test, y_pred))
print(f"Roc:Auc {roc_auc_score(y_test, y_pred)}")

