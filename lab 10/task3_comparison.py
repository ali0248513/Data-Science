import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, roc_auc_score)

out = []
def log(*a):
    line = " ".join(str(x) for x in a)
    print(line)
    out.append(line)

df = pd.read_csv("bank.csv", sep=";")
numeric = ["age", "balance", "campaign", "previous"]
categorical = ["job", "education", "housing", "loan"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# 60% train, 40% temp -> temp split in half = 20% validation, 20% test
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.40, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

log("Dataset rows:", len(df))
log(f"Train/val/test rows: {len(X_train)} / {len(X_val)} / {len(X_test)}")

def build(estimator):
    pre = ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)])
    return Pipeline([("prepare", pre), ("model", estimator)])

candidates = []
for k in (3, 5, 9):
    candidates.append((f"KNN (n_neighbors={k})", "KNN", f"n_neighbors={k}",
                       lambda k=k: KNeighborsClassifier(n_neighbors=k)))
for d in (3, 5, 8):
    candidates.append((f"Decision Tree (max_depth={d})", "Decision Tree", f"max_depth={d}",
                       lambda d=d: DecisionTreeClassifier(max_depth=d, random_state=42)))

log("\nValidation F1-scores")
best = None
for label, family, setting, make in candidates:
    pipe = build(make())
    pipe.fit(X_train, y_train)
    f1 = f1_score(y_val, pipe.predict(X_val), zero_division=0)
    log(f"{label:<32} validation F1 = {f1:.3f}")
    if best is None or f1 > best[0]:
        best = (f1, label, family, setting, make)

val_f1, label, family, setting, make = best
log(f"\nChosen classifier: {family}")
log(f"Selected setting: {setting}  (validation F1 = {val_f1:.3f})")

# Final evaluation on untouched test set, only for the chosen pipeline
final = build(make())
final.fit(X_train, y_train)
pred = final.predict(X_test)
proba = final.predict_proba(X_test)[:, 1]
cm = confusion_matrix(y_test, pred)
p = precision_score(y_test, pred, zero_division=0)
r = recall_score(y_test, pred, zero_division=0)
f1 = f1_score(y_test, pred, zero_division=0)
auc = roc_auc_score(y_test, proba)

log("\nFinal test results")
log("Confusion matrix:\n" + str(cm))
log("Precision:", round(p, 3))
log("Recall:   ", round(r, 3))
log("F1-score: ", round(f1, 3))
log("ROC-AUC:  ", round(auc, 3))

tn, fp, fn, tp = cm.ravel()
log("\nConclusion:")
log(f"The chosen model missed {fn} of {fn + tp} real subscribers (false negatives) "
    f"and found {tp}, giving a recall of {r:.3f}.")
log("Since the 'yes' class is rare, false negatives mean lost customers, so recall "
    "matters as much as precision; a low recall suggests the model should be improved "
    "(e.g. more features or class weighting) before being relied on.")

with open("task3_results.txt", "w") as f:
    f.write("\n".join(out) + "\n")
