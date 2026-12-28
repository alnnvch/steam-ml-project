# here I prepare data: load, scale and split it into train, val, test
# then the scaler is saved to scaler.joblib. The scaler is fitted on the training set only, to avoid data leakage
import pandas as pa
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

COLS_TO_SCALE = ["Price", "release_year", "release_month"]


def load_data():
    df = pa.read_csv("model_data.csv")
    X = df.drop(columns="target")
    y = df["target"]

    # split: 70% train, 15% validation, 15% test
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=42
    )
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_val_scaled = X_val.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[COLS_TO_SCALE] = scaler.fit_transform(X_train[COLS_TO_SCALE])
    X_val_scaled[COLS_TO_SCALE] = scaler.transform(X_val[COLS_TO_SCALE])
    X_test_scaled[COLS_TO_SCALE] = scaler.transform(X_test[COLS_TO_SCALE])
    joblib.dump(scaler, "scaler.joblib") #saved for predict.py
    return X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test

if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test = load_data()
    print("train:", X_train.shape, "| share well rated:", round(y_train.mean(), 4))
    print("val:  ", X_val.shape, "| share well rated:", round(y_val.mean(), 4))
    print("test: ", X_test.shape, "| share well rated:", round(y_test.mean(), 4))