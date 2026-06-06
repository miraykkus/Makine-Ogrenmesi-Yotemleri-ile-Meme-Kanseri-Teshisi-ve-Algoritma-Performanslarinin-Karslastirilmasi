import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import warnings

warnings.filterwarnings("ignore")

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV,
    cross_val_score
)

from sklearn.preprocessing import StandardScaler

from sklearn.feature_selection import (
    SelectKBest,
    mutual_info_classif
)

from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_score,
    recall_score,
    f1_score
)

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

# =========================
# Veri setini okuma
# =========================

df = pd.read_csv("breast-cancer.csv")

# id kaldır
if "id" in df.columns:
    df = df.drop("id", axis=1)

# diagnosis sayıya çevir
df["diagnosis"] = df["diagnosis"].map({"M":1, "B":0})

# =========================
# X ve y
# =========================

X = df.drop("diagnosis", axis=1)
y = df["diagnosis"]

# =========================
# train test split
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# Cross Validation
# =========================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# =========================
# Pipeline
# =========================

pipe = Pipeline([

    ("scaler", StandardScaler()),

    ("selector", SelectKBest(
        score_func=mutual_info_classif
    )),

    ("model", LogisticRegression())

])

# =========================
# Modeller + Hyperparameter
# =========================

param_grids = {

    "Logistic Regression": {

        "selector__k":[10,15,20],

        "model":[LogisticRegression()],

        "model__C":[0.01,0.1,1,10]
    },

    "SVM": {

        "selector__k":[10,15,20],

        "model":[SVC(probability=True)],

        "model__C":[0.1,1,10],

        "model__kernel":["linear","rbf"]
    },

    "Random Forest": {

        "selector__k":[10,15,20],

        "model":[RandomForestClassifier()],

        "model__n_estimators":[100,200],

        "model__max_depth":[3,5,10]
    }

}

results = {}

best_models = {}

# =========================
# Eğitim
# =========================

for name, params in param_grids.items():

    print("\n===================================")
    print(name)
    print("===================================")

    grid = GridSearchCV(

        estimator=pipe,

        param_grid=params,

        cv=cv,

        scoring="roc_auc",

        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_

    best_models[name] = best_model

    print("\nBest Parameters")
    print(grid.best_params_)

    # =========================
    # Cross Validation
    # =========================

    cv_scores = cross_val_score(

        best_model,

        X_train,

        y_train,

        cv=cv,

        scoring="roc_auc"
    )

    print("\nCV ROC-AUC Mean:", cv_scores.mean())

    # =========================
    # Tahmin
    # =========================

    y_pred = best_model.predict(X_test)

    y_prob = best_model.predict_proba(X_test)[:,1]

    # =========================
    # Metrikler
    # =========================

    acc = accuracy_score(y_test, y_pred)

    precision = precision_score(y_test, y_pred)

    recall = recall_score(y_test, y_pred)

    f1 = f1_score(y_test, y_pred)

    roc_auc = roc_auc_score(y_test, y_prob)

    results[name] = roc_auc

    TN, FP, FN, TP = confusion_matrix(y_test, y_pred).ravel()

    specificity = TN / (TN + FP)

    print("Specificity:", specificity)

    print("\nAccuracy:", acc)

    print("Precision:", precision)

    print("Recall:", recall)

    print("F1 Score:", f1)

    print("ROC-AUC:", roc_auc)

    print("\nClassification Report")

    print(classification_report(y_test, y_pred))

    # =========================
    # Confusion Matrix
    # =========================

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(5,4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues"
    )

    plt.title(name + " Confusion Matrix")

    plt.xlabel("Predicted")

    plt.ylabel("Actual")

    plt.show()

    # =========================
    # ROC Curve
    # =========================

    fpr, tpr, thresholds = roc_curve(y_test, y_prob)

    plt.figure(figsize=(6,5))

    plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")

    plt.plot([0,1],[0,1],'--')

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title(name + " ROC Curve")

    plt.legend()

    plt.show()

# =========================
# Sonuç Karşılaştırma
# =========================

plt.figure(figsize=(8,5))

plt.bar(results.keys(), results.values())

plt.ylabel("ROC-AUC")

plt.title("Model ROC-AUC Comparison")

plt.xticks(rotation=15)

plt.show()

# =========================
# SHAP ANALYSIS
# =========================

print("\n===================================")
print("SHAP ANALYSIS")
print("===================================")

rf_model = best_models["Random Forest"]

# pipeline içinden parçaları al
scaler = rf_model.named_steps["scaler"]

selector = rf_model.named_steps["selector"]

model = rf_model.named_steps["model"]

# transform
X_test_scaled = scaler.transform(X_test)

X_test_selected = selector.transform(X_test_scaled)

selected_features = X.columns[
    selector.get_support()
]

# shap
explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_test_selected)

shap.summary_plot(

    shap_values,

    X_test_selected,

    feature_names=selected_features
)