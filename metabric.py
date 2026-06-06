import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

# =========================
# 1. LOAD DATA
# =========================

df = pd.read_csv("METABRIC_RNA_Mutation.csv")

# =========================
# 2. CLEANING
# =========================

df = df.loc[:, df.isnull().mean() < 0.3]
df = df.select_dtypes(include=[np.number])
df = df.dropna()

# =========================
# 3. TARGET CREATION
# =========================

median_survival = df.iloc[:, -1].median()
y = (df.iloc[:, -1] < median_survival).astype(int)
X = df.iloc[:, :-1]

# =========================
# 4. TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# =========================
# 5. STANDARDIZATION
# =========================

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================
# 6. PCA
# =========================

pca = PCA(n_components=0.95)
X_train = pca.fit_transform(X_train)
X_test = pca.transform(X_test)

print("PCA components:", pca.n_components_)

# =========================
# 7. MODELS
# =========================

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "SVM": SVC(probability=True),
    "Random Forest": RandomForestClassifier()
}

# =========================
# 8. TRAINING
# =========================

results = {}

for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # =========================
    # METRICS
    # =========================

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    cm = confusion_matrix(y_test, y_pred)

    TN, FP, FN, TP = cm.ravel()
    specificity = TN / (TN + FP)

    results[name] = auc

    # =========================
    # PRINT RESULTS
    # =========================

    print("\n====================")
    print(name)
    print("Accuracy:", acc)
    print("Precision:", prec)
    print("Recall:", rec)
    print("F1 Score:", f1)
    print("Specificity:", specificity)
    print("ROC-AUC:", auc)

    # =========================
    # CONFUSION MATRIX
    # =========================

    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(name + " Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

    # =========================
    # ROC CURVE
    # =========================

    fpr, tpr, _ = roc_curve(y_test, y_prob)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC={auc:.3f}")
    plt.plot([0,1],[0,1],"--")
    plt.title(name + " ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.show()

# =========================
# 9. MODEL COMPARISON
# =========================

plt.figure(figsize=(6,4))
plt.bar(results.keys(), results.values())
plt.title("METABRIC ROC-AUC Comparison")
plt.ylabel("AUC")
plt.xticks(rotation=20)
plt.show()

# =========================
# 10. SHAP (FINAL FIX - SAFE VERSION)
# =========================

import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

print("\n====================")
print("SHAP ANALYSIS")
print("====================")

rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)

explainer = shap.TreeExplainer(rf_model)

# 🔥 IMPORTANT: modern safe SHAP call
shap_values = explainer(X_test)

# class 1 (malignant)
shap_class_1 = shap_values.values[:, :, 1]

print("SHAP shape fixed:", shap_class_1.shape)
print("X_test shape:", X_test.shape)

# =========================
# SUMMARY PLOT
# =========================

shap.summary_plot(
    shap_class_1,
    X_test,
    feature_names=[f"PC{i+1}" for i in range(X_test.shape[1])],
    show=False
)

plt.title("SHAP Summary Plot - METABRIC")
plt.show()

# =========================
# FEATURE IMPORTANCE
# =========================

mean_shap = np.mean(np.abs(shap_class_1), axis=0)

shap_df = pd.DataFrame({
    "Feature": [f"PC{i+1}" for i in range(X_test.shape[1])],
    "Mean_SHAP": mean_shap
})

shap_df = shap_df.sort_values("Mean_SHAP", ascending=False)

print("\nTOP 10 FEATURES:")
print(shap_df.head(10))