import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, roc_auc_score)

out = []
def log(*a):
    line = " ".join(str(x) for x in a)
    print(line)
    out.append(line)

df = pd.read_csv("bank.csv", sep=";")
numeric = ["balance", "campaign"]
categorical = ["education", "marital"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

log("Dataset rows:", len(df))
log(f"Train/test rows: {len(X_train)} / {len(X_test)}")

def run(depth):
    pre = ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)])
    model = Pipeline([("prepare", pre),
                      ("model", DecisionTreeClassifier(max_depth=depth, random_state=42))])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    p = round(precision_score(y_test, pred, zero_division=0), 3)
    r = round(recall_score(y_test, pred, zero_division=0), 3)
    f1 = round(f1_score(y_test, pred, zero_division=0), 3)
    auc = round(roc_auc_score(y_test, proba), 3)
    log(f"\nDepth {depth}")
    log("Confusion matrix:\n" + str(confusion_matrix(y_test, pred)))
    log("Precision:", p)
    log("Recall:   ", r)
    log("F1-score: ", f1)
    log("ROC-AUC:  ", auc)
    return f1, auc

res = {d: run(d) for d in (4, 8)}

log("\nComparison")
log(f"{'depth':<8}{'F1-score':<12}{'ROC-AUC':<10}")
for d, (f1, auc) in res.items():
    log(f"{d:<8}{f1:<12}{auc:<10}")

if res[4][0] > res[8][0]:
    log("\nDepth 4 has the better test F1.")
elif res[8][0] > res[4][0]:
    log("\nDepth 8 has the better test F1.")
else:
    log("\nBoth depths have the same test F1.")

with open("task2_results.txt", "w") as f:
    f.write("\n".join(out) + "\n")
