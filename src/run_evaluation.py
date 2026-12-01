"""Run from project root: python -m src.run_evaluation."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve
from sklearn import __version__ as sklearn_version
from . import preprocessing as pp
from .lr_models import create_all_models
from .nonlinear_models import make_searches
from .evaluation import evaluate
ROOT = Path(__file__).resolve().parents[1]

def run(root=ROOT, n_jobs=2):
    root=Path(root); res=root/'results'; fig=root/'figures'
    X,y=pp.encode_xy(pp.load_rice(root/'data/Rice_Cammeo_Osmancik.arff'))
    Xtr,Xte,ytr,yte=pp.make_split(X,y)
    for part,actual in [('train',Xtr.index),('test',Xte.index)]:
        for prefix in ['', 'lr_']:
            np.testing.assert_array_equal(actual.to_numpy(),pd.read_csv(res/f'{prefix}{part}_indices.csv')['row_index'].to_numpy())
    assert not set(Xtr.index)&set(Xte.index)
    settings=json.loads((res/'lr_model_settings.json').read_text())
    assert settings['random_state']==pp.RANDOM_STATE and settings['feature_names']==X.columns.tolist()
    assert settings['class_encoding']==pp.CLASS_ENCODING
    lr=create_all_models(ridge_C=settings['ridge']['C'],lasso_C=settings['lasso']['C'])
    models=dict(zip(['Unregularized LR','Ridge LR','Lasso LR'],lr.values()))
    cv_rows=[]; selected={}
    for name,model in models.items():
        scores=cross_val_score(model,Xtr,ytr,cv=pp.make_cv(),scoring='accuracy',n_jobs=n_jobs)
        cv_rows.append({'Model':name,'Mean CV Accuracy':scores.mean(),'CV Std':scores.std()})
        model.fit(Xtr,ytr)
        selected[name]={'C':str(model.named_steps['model'].C),'solver':model.named_steps['model'].solver}
    for name,search in make_searches(n_jobs).items():
        search.fit(Xtr,ytr); models[name]=search.best_estimator_
        cv_rows.append({'Model':name,'Mean CV Accuracy':search.best_score_,'CV Std':search.cv_results_['std_test_score'][search.best_index_]})
        selected[name]=search.best_params_
        pd.DataFrame(search.cv_results_).to_csv(res/f"{name.lower().replace(' ','_')}_cv.csv",index=False)
    # Held-out predictions only after all model settings are fixed.
    preds=pd.DataFrame({'row_index':Xte.index,'true_label':yte.to_numpy()}); rows=[]; curves={}
    for name,model in models.items():
        pred=model.predict(Xte); score=model.decision_function(Xte) if name=='RBF SVM' else model.predict_proba(Xte)[:,1]
        assert list(model.classes_)==[0,1]
        rows.append({'Model':name,**evaluate(yte,pred,score)})
        preds[name+' prediction']=pred; preds[name+' score']=score
        fpr,tpr,_=roc_curve(yte,score); curves[name]=(fpr,tpr)
    metrics=pd.DataFrame(rows).set_index('Model').join(pd.DataFrame(cv_rows).set_index('Model'))
    metrics.to_csv(res/'model_comparison.csv'); preds.to_csv(res/'test_predictions.csv',index=False)
    error_cols=[]
    for name in models:
        c=name+' error'; preds[c]=preds[name+' prediction']!=preds.true_label; error_cols.append(c)
    preds['models_wrong']=preds[error_cols].sum(axis=1)
    errors=preds.loc[preds.models_wrong>0].merge(Xte.reset_index(names='row_index'),on='row_index')
    errors.sort_values(['models_wrong','row_index'],ascending=[False,True]).to_csv(res/'error_analysis.csv',index=False)
    pd.DataFrame({a:{b:int((preds[a]&preds[b]).sum()) for b in error_cols} for a in error_cols}).to_csv(res/'error_overlap.csv')
    coefficients=pd.DataFrame({name:model.named_steps['model'].coef_[0] for name,model in list(models.items())[:3]},index=X.columns)
    coefficients.to_csv(res/'lr_coefficients_refit.csv',index_label='Feature')
    old=pd.read_csv(res/'lr_coefficients.csv').set_index('Feature')
    diff=coefficients.to_numpy()-old.loc[X.columns,['Baseline','Ridge','Lasso']].to_numpy()
    (res/'evaluation_settings.json').write_text(json.dumps({'sklearn_version':sklearn_version,'seed':pp.RANDOM_STATE,'cv_folds':pp.CV_FOLDS,'positive_class':'Osmancik','selection_metric':'accuracy','n_train':len(Xtr),'n_test':len(Xte),'settings':selected,'max_abs_lr_coefficient_difference_from_member2':float(np.abs(diff).max()),'all_models_wrong':int((preds.models_wrong==len(models)).sum()),'any_model_wrong':int((preds.models_wrong>0).sum())},indent=2))
    f,axes=plt.subplots(2,3,figsize=(11,7),layout='constrained')
    for ax,name in zip(axes.flat,models):
        ConfusionMatrixDisplay.from_predictions(yte,preds[name+' prediction'],labels=[0,1],display_labels=['Cammeo','Osmancik'],cmap='Blues',colorbar=False,ax=ax,im_kw={'vmin':0,'vmax':int(yte.value_counts().max())}); ax.set_title(name)
    axes.flat[-1].axis('off'); f.suptitle('Held-out confusion matrices (n=762)'); f.savefig(fig/'confusion_matrices.png',dpi=200); plt.close(f)
    f,ax=plt.subplots(figsize=(7,5))
    for name,(fpr,tpr) in curves.items(): ax.plot(fpr,tpr,label=f"{name} (AUC={metrics.loc[name,'ROC-AUC']:.4f})")
    ax.plot([0,1],[0,1],'k--',linewidth=1); ax.set(xlabel='False positive rate',ylabel='True positive rate',title='Held-out ROC curves',xlim=(0,1),ylim=(0,1.02)); ax.legend(loc='lower right'); f.tight_layout(); f.savefig(fig/'roc_curves.png',dpi=200); plt.close(f)
    f,ax=plt.subplots(figsize=(9,5)); metrics[['Accuracy','Precision','Recall','F1','ROC-AUC']].plot.bar(ax=ax,rot=15); ax.set(ylabel='Score',ylim=(0,1.05),title='Held-out model comparison'); ax.legend(ncol=3,loc='lower center'); f.tight_layout(); f.savefig(fig/'model_comparison.png',dpi=200); plt.close(f)
    f,ax=plt.subplots(figsize=(8,4.5)); ax.barh(metrics.index,metrics.Errors); ax.bar_label(ax.containers[0]); ax.set(xlabel='Incorrect test predictions',title='Errors on the shared test split'); ax.invert_yaxis(); f.tight_layout(); f.savefig(fig/'errors.png',dpi=200); plt.close(f)
    print(metrics.round(4).to_string()); print(json.dumps(selected,indent=2)); return metrics

if __name__=='__main__': run()
