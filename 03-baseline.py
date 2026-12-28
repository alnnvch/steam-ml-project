# Baseline model (logistic regression)
# trains on the training set, reports validation and test scores, and prints
# the learned weights. The 55% reference is the accuracy of always guessing "well-rated"
import pandas as pa
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from data_prep import load_data

pa.set_option("display.max_columns", None)

# data
X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test = load_data()
print("Always guess 'well rated':", round(max(y_test.mean(), 1 - y_test.mean()), 3))

# train
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

# evaluate on the validation set (probabilities = chance of class 1 "well-rated")
val_pred = model.predict(X_val_scaled)
val_proba = model.predict_proba(X_val_scaled)[:, 1]
print("Accuracy(val):", accuracy_score(y_val, val_pred))
print("AUC(val):", roc_auc_score(y_val, val_proba))

# which features push the prediction up or down
weights = pa.Series(model.coef_[0], index=X_train_scaled.columns)
print(weights.sort_values())

# evaluate on the test set, used only once
test_pred = model.predict(X_test_scaled)
test_proba = model.predict_proba(X_test_scaled)[:, 1]
print("Accuracy(test):", accuracy_score(y_test, test_pred))
print("AUC(test):", roc_auc_score(y_test, test_proba))