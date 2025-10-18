import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from tabulate import tabulate
from sklearn.tree import DecisionTreeClassifier

# تحميل البيانات
data = pd.read_csv(r"c:\Users\laptops Zone\Downloads\ML\diabetes.csv")

# عرض أول خمسة صفوف
print("First five rows of the dataset:")
print(data.head())


def entropy(y):
    """حساب الانتروبي لمتجه من التسميات (0/1 أو عامة).

    y: array-like (0/1 or categorical integers)
    returns: entropy (bits)
    """
    # ensure integer numpy array
    y = np.asarray(y)
    if y.size == 0:
        return 0.0
    # for general integer labels (not necessarily 0/1)
    vals, counts = np.unique(y, return_counts=True)
    ps = counts / counts.sum()
    ps = ps[ps > 0]
    return -np.sum(ps * np.log2(ps))


def information_gain_continuous(X_feature, y):
    """احسب أفضل information gain وتقسيم عتبة لخاصية مستمرة.

    Strategy: ننظر إلى النقاط الوسيطة بين القيم المميزة ونختار أفضل عتبة.
    Returns: (best_gain, best_threshold)
    """
    X = np.asarray(X_feature, dtype=float)
    y = np.asarray(y)
    if X.size == 0:
        return 0.0, None
    parent_entropy = entropy(y)
    # sort by feature
    sort_idx = np.argsort(X)
    Xs = X[sort_idx]
    ys = y[sort_idx]
    unique_vals = np.unique(Xs)
    if unique_vals.size == 1:
        return 0.0, None
    # candidate thresholds: midpoints between consecutive unique values
    thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2.0
    best_gain = -np.inf
    best_thr = None
    n = len(Xs)
    for thr in thresholds:
        left_mask = Xs <= thr
        right_mask = Xs > thr
        n_left = left_mask.sum()
        n_right = right_mask.sum()
        if n_left == 0 or n_right == 0:
            continue
        e_left = entropy(ys[left_mask])
        e_right = entropy(ys[right_mask])
        child_entropy = (n_left / n) * e_left + (n_right / n) * e_right
        gain = parent_entropy - child_entropy
        if gain > best_gain:
            best_gain = gain
            best_thr = thr
    if best_gain == -np.inf:
        best_gain = 0.0
    return best_gain, best_thr


def ENTROPG(feature_values, labels):
    """واجهة بسيطة اسمها ENTROPG كما طلبت — تحسب أفضل information gain و threshold لخاصية.

    feature_values: array-like للقيم (مستمر عادة)
    labels: array-like للتسميات (0/1)
    returns: dict { 'gain': float, 'threshold': float or None }
    """
    gain, thr = information_gain_continuous(feature_values, labels)
    return {'gain': float(gain), 'threshold': None if thr is None else float(thr)}

# فصل الميزات عن الهدف
X = data.drop("Outcome", axis=1)  # Outcome هي العمود الهدف (0 أو 1)
y = data["Outcome"]

# تقسيم البيانات إلى تدريب واختبار
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# إنشاء وتدريب نموذج اللوجستك ريغريشن
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# التنبؤ
y_pred = model.predict(X_test)

# تقييم النموذج
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred, output_dict=True)

print("\n📊 Model Accuracy:")
print(f"Accuracy: {accuracy:.4f}")

print("\n🧮 Confusion Matrix:")
conf_table = tabulate(conf_matrix, headers=["Pred 0", "Pred 1"], showindex=["True 0", "True 1"], tablefmt="fancy_grid")
print(conf_table)

print("\n📋 Classification Report:")
report_table = tabulate([
    ["Precision", class_report['0']['precision'], class_report['1']['precision'], class_report['weighted avg']['precision']],
    ["Recall", class_report['0']['recall'], class_report['1']['recall'], class_report['weighted avg']['recall']],
    ["F1-score", class_report['0']['f1-score'], class_report['1']['f1-score'], class_report['weighted avg']['f1-score']],
    ["Support", class_report['0']['support'], class_report['1']['support'], class_report['weighted avg']['support']]
], headers=["Metric", "Class 0", "Class 1", "Weighted Avg"], tablefmt="fancy_grid")
print(report_table)


# ------------------ Decision tree entropy/gain demo ------------------
print('\n🔎 Decision tree — ENTROPG (information gain) per feature on training set:')
for col in X_train.columns:
    res = ENTROPG(X_train[col].values, y_train.values)
    gain = res['gain']
    thr = res['threshold']
    if thr is None:
        print(f"- {col}: gain={gain:.6f} (no split)")
    else:
        print(f"- {col}: best gain={gain:.6f} at threshold={thr:.6f}")

# ----------------------------------
# Train and evaluate a Decision Tree classifier and print its accuracy
# ----------------------------------
print('\n🌲 Decision Tree — training and evaluation:')
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)
dt_acc = accuracy_score(y_test, dt_pred)
dt_cm = confusion_matrix(y_test, dt_pred)
dt_report = classification_report(y_test, dt_pred, output_dict=True)

print('\n📊 Decision Tree Accuracy:')
print(f"Accuracy: {dt_acc:.4f}")

print('\n🧮 Decision Tree Confusion Matrix:')
dt_conf_table = tabulate(dt_cm, headers=["Pred 0", "Pred 1"], showindex=["True 0", "True 1"], tablefmt="fancy_grid")
print(dt_conf_table)

print('\n📋 Decision Tree Classification Report:')
dt_report_table = tabulate([
    ["Precision", dt_report['0']['precision'], dt_report['1']['precision'], dt_report['weighted avg']['precision']],
    ["Recall", dt_report['0']['recall'], dt_report['1']['recall'], dt_report['weighted avg']['recall']],
    ["F1-score", dt_report['0']['f1-score'], dt_report['1']['f1-score'], dt_report['weighted avg']['f1-score']],
    ["Support", dt_report['0']['support'], dt_report['1']['support'], dt_report['weighted avg']['support']]
], headers=["Metric", "Class 0", "Class 1", "Weighted Avg"], tablefmt="fancy_grid")
print(dt_report_table)
