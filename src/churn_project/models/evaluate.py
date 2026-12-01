from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report

def evaluate(model, X_test, y_test, threshold):

    probas = model.predict_proba(X_test)[:,1]
    
    preds = (probas >= threshold).astype(int)

    return {
        "accuracy": accuracy_score(y_test, preds),
        "precision":precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1": f1_score(y_test, preds),
        "roc_auc": roc_auc_score(y_test, probas),
        "CM": confusion_matrix(y_test, preds)
    }
