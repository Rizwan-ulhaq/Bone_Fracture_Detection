"""Evaluation: classification report, confusion matrix and ROC curve."""
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)


def evaluate(model, generator, class_names=("normal", "fractured")) -> dict:
    generator.reset()
    probs = model.predict(generator).ravel()
    preds = (probs >= 0.5).astype(int)
    truth = generator.classes
    results = {
        "accuracy": float(accuracy_score(truth, preds)),
        "roc_auc": float(roc_auc_score(truth, probs)),
        "confusion_matrix": confusion_matrix(truth, preds).tolist(),
        "report": classification_report(truth, preds, target_names=list(class_names)),
    }
    return results


def roc_points(model, generator):
    generator.reset()
    probs = model.predict(generator).ravel()
    fpr, tpr, _ = roc_curve(generator.classes, probs)
    return fpr, tpr
