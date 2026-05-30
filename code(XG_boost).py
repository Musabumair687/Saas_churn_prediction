

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,roc_auc_score,accuracy_score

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
df["low_activity_flag"] = (df["days_since_active"] > 100).astype(int)
df["low_wallet_flag"] = (df["points_in_wallet"] < 200).astype(int)


df["points_in_wallet"] = df["points_in_wallet"].clip(upper=5000)

df["high_risk"] = (
    (df["points_in_wallet"] < 200) &
    (df["days_since_active"] > 100) &
    (df["avg_frequency_login_days"] > 20)
).astype(int)





# Define features and target

X = df.drop(["churn","security_no","referral_id","joining_date","last_visit_time"], axis=1)   # features
y = df["churn"]                  # target
X = X.drop(["plan_tier"], axis=1)
X = X.drop([
    "api_calls_90d",
    "logins_90d",
    "active_days_90d",
    "session_minutes_90d",
    "days_since_last_login"
], axis=1)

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
from xgboost import XGBClassifier

xgb_pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    reg_alpha=2,
    reg_lambda=3,
    subsample=0.6,
    colsample_bytree=0.6,
    scale_pos_weight = 3,
    random_state=42
))
])

xgb_pipeline.fit(X_train, y_train)

# saving our model
import joblib

joblib.dump(xgb_pipeline, "churn_model.pkl")
joblib.dump(X.columns.tolist(), "feature_columns.pkl")


y_pred = xgb_pipeline.predict(X_test)

# Evaluation
print(classification_report(y_test, y_pred))
print(accuracy_score(y_test, y_pred))
y_prob = xgb_pipeline.predict_proba(X_test)[:, 1]
print(f"Roc:Auc {roc_auc_score(y_test, y_prob)}")
from sklearn.metrics import confusion_matrix,precision_score,recall_score
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)
print(cm)
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))

from sklearn.model_selection import cross_val_score

scores = cross_val_score(xgb_pipeline, X, y, cv=5, scoring="roc_auc")
print("Roc via cross validation",scores.mean())


importances = xgb_pipeline.named_steps["model"].feature_importances_
feature_names = xgb_pipeline.named_steps["preprocessing"].get_feature_names_out()

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values(by="importance", ascending=False)

print(importance_df.head(10))

""" precision    recall  f1-score   support

           0       0.94      0.91      0.93      5094
           1       0.93      0.95      0.94      6004

    accuracy                           0.93     11098
   macro avg       0.94      0.93      0.93     11098
weighted avg       0.93      0.93      0.93     11098

Roc:Auc 0.977013900823087
Roc via cross validation 0.9757485529672767
[1.2126572e-03 1.1453052e-03 1.2274765e-03 2.3423289e-03 1.1208319e-03
 3.0580137e-02 1.0302197e-03 9.6146634e-04 6.7929723e-03 1.0218446e-03
 9.2186022e-04 1.0086789e-03 1.3019964e-03 1.0876734e-03 0.0000000e+00
 9.5598720e-04 1.6163057e-03 1.1652323e-03 9.8722638e-04 1.1754282e-03
 1.2354651e-03 9.3403651e-04 9.3792542e-04 1.0251770e-03 1.3401903e-03
 1.5608391e-03 1.1009686e-03 9.0831978e-04 1.1467941e-03 1.3820661e-03
 1.1156583e-03 1.4437743e-03 0.0000000e+00 1.1483359e-03 0.0000000e+00
 1.0689738e-03 0.0000000e+00 8.6855981e-04 0.0000000e+00 1.2989300e-03
 1.0608376e-03 1.0488578e-03 9.1214722e-04 9.7688043e-04 9.4556238e-04
 7.9999905e-04 4.0245834e-03 4.3556062e-03 4.5831478e-03 1.4655383e-03
 3.9529991e-03 8.6404788e-01 3.5654321e-02 0.0000000e+00]
PS M:\Saas Churn prediction> """

