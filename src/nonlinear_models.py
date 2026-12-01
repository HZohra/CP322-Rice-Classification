"""Training-only hyperparameter search for nonlinear models."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from .preprocessing import RANDOM_STATE, make_cv, scaler_pipeline

def make_searches(n_jobs=2):
    grids = {
        'Random Forest': (RandomForestClassifier(random_state=RANDOM_STATE,n_jobs=1), {'n_estimators':[100,200], 'max_depth':[5,10,None], 'min_samples_leaf':[1,5]}),
        'RBF SVM': (scaler_pipeline(SVC(kernel='rbf',random_state=RANDOM_STATE)), {'model__C':[0.1,1,10,100], 'model__gamma':['scale',0.01,0.1,1]})}
    return {name:GridSearchCV(model,grid,cv=make_cv(),scoring='accuracy',n_jobs=n_jobs,refit=True,return_train_score=True,error_score='raise') for name,(model,grid) in grids.items()}
