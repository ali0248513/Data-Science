import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, roc_auc_score)

out = []
def log(*a):
    line = " ".join(str(x) for x in a)
    print(line)
    out.append(line)

df = pd.read_csv("bank.csv", sep=";")
numeric = ["age", "balance"]
categorical = ["job", "housing"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

log("Dataset rows:", len(df))
log(f"Train/test rows: {len(X_train)} / {len(X_test)}")

pre = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)])
model = Pipeline([("prepare", pre),
                  ("model", KNeighborsClassifier(n_neighbors=3))])
model.fit(X_train, y_train)

pred = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 1]

log("\nKNN (n_neighbors=3)")
log("Confusion matrix:\n" + str(confusion_matrix(y_test, pred)))
log("Precision:", round(precision_score(y_test, pred, zero_division=0), 3))
log("Recall:   ", round(recall_score(y_test, pred, zero_division=0), 3))
log("F1-score: ", round(f1_score(y_test, pred, zero_division=0), 3))
log("ROC-AUC:  ", round(roc_auc_score(y_test, proba), 3))

log("\nExplanation:")
log("False positive: the model predicts a client will subscribe, but they do not, so the bank wastes a call/offer on them.")
log("False negative: the model predicts a client will not subscribe, but they would have, so the bank misses a real customer.")

with open("task1_results.txt", "w") as f:
    f.write("\n".join(out) + "\n")
