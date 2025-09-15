import numpy as np
import pickle
import os
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import classification_report, roc_auc_score

def train_IF(X, contamination=0.05, n_estimators=100):
    """Entraîne Isolation Forest avec contamination et n_estimators tunables."""
    clf = IsolationForest(
        contamination=contamination, 
        n_estimators=n_estimators,
        random_state=42
    )
    clf.fit(X)
    print("Isolation Forest model trained successfully")
    return clf

def train_lof(X, contamination=0.05, n_neighbors=20):
    """Entraîne LOF avec contamination et n_neighbors tunables."""
    lof = LocalOutlierFactor(
        n_neighbors=n_neighbors, 
        contamination=contamination
    )
    lof.fit(X)
    print("LOF model trained successfully")
    return lof

def predict_scores(clf, X):
    """Prédit les scores pour IF (decision_function : plus bas = anomalie)."""
    return clf.decision_function(X)

def anomaly_scores(lof, X):
    """Calcule les scores d'anomalie pour LOF (plus haut = plus anomalie)."""
    if not hasattr(lof, 'negative_outlier_factor_'):
        lof.fit(X)
    scores = -lof.negative_outlier_factor_
    print(f"Anomaly scores for the LOF model (sample): {scores[:5]}")
    return scores

def save_model(model, name, path):
    """Sauvegarde le modèle avec pickle."""
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, f"{name}_model.pkl"), 'wb') as f:
        pickle.dump(model, f)
    print(f"Modèle {name} sauvé dans {path}")

# Fonction bonus pour évaluation (utilise np pour mapping)
def evaluate_model(y_true, y_pred, y_scores, model_name):
    y_pred_mapped = np.where(y_pred == -1, 1, 0)  # Map -1 (anomalie) → 1 (fraude)
    print(f"\n{model_name}:")
    print(classification_report(y_true, y_pred_mapped))
    print(f"ROC AUC: {roc_auc_score(y_true, y_scores):.4f}")
    return y_pred_mapped