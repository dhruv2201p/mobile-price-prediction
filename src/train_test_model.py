import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from xgboost import XGBRegressor

# Load dataset
df = pd.read_csv("data/preprocessed_mobile.csv")

# Features and target
X = df.drop("price(INR)", axis=1)
y = df["price(INR)"]

# Categorical columns
categorical_columns = [
    "oem",
    "model",
    "network_gprs",
    "network_edge",
    "launch_status"
]

# Numerical columns
numerical_columns = [
    col for col in X.columns
    if col not in categorical_columns
]

# OneHotEncoder
encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

X_encoded = encoder.fit_transform(
    X[categorical_columns]
)

encoded_columns = encoder.get_feature_names_out(
    categorical_columns
)

X_encoded = pd.DataFrame(
    X_encoded,
    columns=encoded_columns,
    index=X.index
)

# Final dataframe
X_final = pd.concat(
    [
        X[numerical_columns],
        X_encoded
    ],
    axis=1
)

feature_columns = X_final.columns.tolist()

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X_final,
    y,
    test_size=0.2,
    random_state=42
)

# Model
model = XGBRegressor(
    n_estimators=604,
    learning_rate=0.2163584864266884,
    max_depth=6,
    subsample=0.7411466087714155,
    colsample_bytree=0.7347822388561307,
    gamma=1.5910116137323707,
    reg_alpha=1.8364640919194297,
    reg_lambda=5.181139281043985,
    random_state=42,
    n_jobs=-1
)

model.fit(
    X_train,
    y_train
)

y_pred = model.predict(X_test)

print("R2 :", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

# Save model
with open("data/best_xgboost_model.pkl","wb") as f:
    pickle.dump(model,f)

# Save encoder
with open("data/encoder.pkl","wb") as f:
    pickle.dump(encoder,f)

# Save feature columns
with open("data/feature_columns.pkl","wb") as f:
    pickle.dump(feature_columns,f)

print("Everything saved successfully.")