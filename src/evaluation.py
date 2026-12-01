"""Shared evaluation; positive class = Osmancik (1)."""
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

def evaluate(y_true, y_pred, y_score):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    return {'Accuracy':accuracy_score(y_true,y_pred), 'Precision':precision_score(y_true,y_pred,zero_division=0), 'Recall':recall_score(y_true,y_pred,zero_division=0), 'F1':f1_score(y_true,y_pred,zero_division=0), 'ROC-AUC':roc_auc_score(y_true,y_score), 'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp),'Cammeo recall':tn/(tn+fp),'Errors':int(fp+fn)}
