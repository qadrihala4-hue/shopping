from pathlib import Path
import json, sys, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_validate
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, precision_recall_curve)
from ucimlrepo import fetch_ucirepo
from knn_from_scratch import KNNFromScratch

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR, RESULTS_DIR, MODELS_DIR = ROOT/'data', ROOT/'results', ROOT/'models'
for p in (DATA_DIR, RESULTS_DIR, MODELS_DIR): p.mkdir(exist_ok=True)
RANDOM_STATE = 42
TARGET = 'Revenue'


def load_data():
    local = DATA_DIR/'online_shoppers_intention.csv'
    if local.exists():
        df = pd.read_csv(local)
    else:
        print('Downloading the official UCI dataset (internet required on first run)...')
        ds = fetch_ucirepo(id=468)
        X, y = ds.data.features.copy(), ds.data.targets.copy()
        df = pd.concat([X, y], axis=1)
        df.to_csv(local, index=False)
    if TARGET not in df.columns:
        raise ValueError(f"Expected target column '{TARGET}'. Found: {list(df.columns)}")
    df[TARGET] = df[TARGET].map(lambda x: 1 if str(x).strip().lower() in ('true','1','yes') else 0).astype(int)
    return df


def make_preprocessor(X, scale_numeric=True):
    cat_cols = X.select_dtypes(include=['object','category','bool']).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]
    num_steps = [('imputer', SimpleImputer(strategy='median'))]
    if scale_numeric: num_steps.append(('scaler', StandardScaler()))
    cat_pipe = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                         ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
    return ColumnTransformer([
        ('num', Pipeline(num_steps), num_cols),
        ('cat', cat_pipe, cat_cols)
    ], remainder='drop'), num_cols, cat_cols


def metrics(y_true, y_pred, y_score):
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'roc_auc': float(roc_auc_score(y_true, y_score))
    }


def main():
    warnings.filterwarnings('ignore', category=FutureWarning)
    df = load_data()
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    print(f'Dataset shape: {df.shape}; positive rate: {y.mean():.3%}')
    # Fixed stratified 60/20/20 split: test remains untouched until final evaluation.
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.25, stratify=y_train_full, random_state=RANDOM_STATE)
    pre, num_cols, cat_cols = make_preprocessor(X_train)
    pre.fit(X_train)
    Xt, Xv, Xte = pre.transform(X_train), pre.transform(X_val), pre.transform(X_test)
    # Save the fitted preprocessing object for transparent inspection.
    joblib.dump(pre, MODELS_DIR/'preprocessor.joblib')

    # Models: a majority-class baseline plus the six course-standard classifiers.
    model_specs = {
        'Baseline_MostFrequent': DummyClassifier(strategy='most_frequent'),
        'Logistic_Regression': LogisticRegression(max_iter=2000, class_weight='balanced', random_state=RANDOM_STATE),
        'KNN': KNeighborsClassifier(n_neighbors=7, weights='distance'),
        'Decision_Tree': DecisionTreeClassifier(max_depth=8, class_weight='balanced', random_state=RANDOM_STATE),
        'Random_Forest': RandomForestClassifier(n_estimators=250, max_depth=None, min_samples_leaf=2,
            class_weight='balanced_subsample', random_state=RANDOM_STATE, n_jobs=-1),
        'Naive_Bayes': GaussianNB(),
        'SVM': SVC(C=1.0, kernel='rbf', probability=True, class_weight='balanced', random_state=RANDOM_STATE)
    }
    fitted, rows = {}, []
    for name, model in model_specs.items():
        if name == 'Baseline_MostFrequent':
            model.fit(X_train, y_train); pred = model.predict(X_val); score = np.zeros(len(y_val))
            fitted[name] = (model, 'raw')
        else:
            model.fit(Xt, y_train)
            pred = model.predict(Xv)
            score = model.predict_proba(Xv)[:,1]
            fitted[name] = (model, 'encoded')
        row = {'model':name, **metrics(y_val, pred, score)}
        rows.append(row)
    val_results = pd.DataFrame(rows).sort_values('roc_auc', ascending=False)
    val_results.to_csv(RESULTS_DIR/'validation_model_comparison.csv', index=False)

    # Select a model using validation ROC-AUC, not the test set.
    eligible = val_results[val_results.model != 'Baseline_MostFrequent']
    best_name = eligible.iloc[0]['model']
    best_model, _ = fitted[best_name]
    # Validation threshold selection uses an explicit illustrative error-cost assumption:
    # missing a likely buyer (FN) costs 3 units; unnecessary outreach (FP) costs 1 unit.
    # These costs must be discussed/adjusted with the intended business user.
    val_scores = best_model.predict_proba(Xv)[:,1]
    candidate_thresholds = np.unique(np.r_[0.0, val_scores, 1.0])
    cost_rows = []
    for threshold in candidate_thresholds:
        p = (val_scores >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, p, labels=[0,1]).ravel()
        cost_rows.append((3*fn + fp, float(threshold), int(fp), int(fn)))
    _, best_threshold, _, _ = min(cost_rows, key=lambda z: (z[0], z[1]))
    pd.DataFrame(cost_rows, columns=['total_error_cost','threshold','false_positives','false_negatives']).to_csv(RESULTS_DIR/'threshold_cost_analysis.csv',index=False)

    # Final single evaluation on untouched test set.
    test_scores = best_model.predict_proba(Xte)[:,1]
    test_pred = (test_scores >= best_threshold).astype(int)
    final_metrics = metrics(y_test, test_pred, test_scores)
    final_metrics.update({'selected_model':best_name, 'validation_selected_threshold':best_threshold,
                          'assumed_false_negative_cost':3, 'assumed_false_positive_cost':1,
                          'train_rows':len(X_train), 'validation_rows':len(X_val), 'test_rows':len(X_test),
                          'positive_rate':float(y.mean())})
    (RESULTS_DIR/'final_test_metrics.json').write_text(json.dumps(final_metrics, indent=2))
    pd.DataFrame(classification_report(y_test, test_pred, output_dict=True, zero_division=0)).T.to_csv(RESULTS_DIR/'classification_report.csv')
    pd.DataFrame(confusion_matrix(y_test, test_pred), index=['Actual_No','Actual_Yes'],
                 columns=['Predicted_No','Predicted_Yes']).to_csv(RESULTS_DIR/'confusion_matrix.csv')

    # Save an inference bundle with preprocessing + chosen estimator.
    bundle = {'preprocessor':pre, 'model':best_model, 'threshold':best_threshold,
              'feature_columns':list(X.columns), 'model_name':best_name}
    joblib.dump(bundle, MODELS_DIR/'purchase_model.joblib')

    # Experiment 1: raw vs scaled numerical features for distance-based KNN.
    exp1=[]
    for scaled in (False, True):
        p,_,_=make_preprocessor(X_train, scale_numeric=scaled)
        a,b=p.fit_transform(X_train),p.transform(X_val)
        m=KNeighborsClassifier(n_neighbors=7, weights='distance').fit(a,y_train)
        s=m.predict_proba(b)[:,1]; pr=(s>=0.5).astype(int)
        exp1.append({'numeric_scaling':scaled, **metrics(y_val,pr,s)})
    pd.DataFrame(exp1).to_csv(RESULTS_DIR/'experiment_scaling.csv',index=False)

    # Required from-scratch implementation: compare NumPy KNN with sklearn KNN on identical encoded inputs.
    scratch = KNNFromScratch(n_neighbors=7).fit(Xt, y_train.to_numpy())
    scratch_scores = scratch.predict_proba(Xv)[:,1]
    scratch_pred = (scratch_scores >= 0.5).astype(int)
    library_knn = KNeighborsClassifier(n_neighbors=7, weights='uniform').fit(Xt, y_train)
    library_scores = library_knn.predict_proba(Xv)[:,1]
    library_pred = library_knn.predict(Xv)
    pd.DataFrame([
        {'implementation':'NumPy_from_scratch', **metrics(y_val,scratch_pred,scratch_scores)},
        {'implementation':'scikit_learn_KNN', **metrics(y_val,library_pred,library_scores)}
    ]).to_csv(RESULTS_DIR/'knn_from_scratch_verification.csv',index=False)

    # Experiment 2: all features vs SelectKBest top 10 (selection fitted on training only).
    exp2=[]
    for selector in (None, SelectKBest(score_func=f_classif,k=min(10,Xt.shape[1]))):
        steps=[]
        if selector is not None: steps.append(('select',selector))
        steps.append(('model',LogisticRegression(max_iter=2000,class_weight='balanced',random_state=RANDOM_STATE)))
        pipe=Pipeline(steps).fit(Xt,y_train)
        s=pipe.predict_proba(Xv)[:,1]; pr=(s>=0.5).astype(int)
        exp2.append({'features':'all' if selector is None else 'top_10', **metrics(y_val,pr,s)})
    pd.DataFrame(exp2).to_csv(RESULTS_DIR/'experiment_feature_selection.csv',index=False)

    # Experiment 3: PCA vs all encoded features for Logistic Regression.
    exp3=[]
    for reducer in (None, PCA(n_components=0.95, random_state=RANDOM_STATE)):
        pipe=Pipeline(([('pca',reducer)] if reducer else []) + [('model',LogisticRegression(max_iter=2000,class_weight='balanced',random_state=RANDOM_STATE))]).fit(Xt,y_train)
        s=pipe.predict_proba(Xv)[:,1]; pr=(s>=0.5).astype(int)
        exp3.append({'representation':'all_encoded_features' if reducer is None else 'PCA_95_percent_variance', **metrics(y_val,pr,s)})
    pd.DataFrame(exp3).to_csv(RESULTS_DIR/'experiment_pca.csv',index=False)

    # Leakage-risk investigation: compare Logistic Regression with/without PageValues.
    # PageValues is session analytics that may be close to the purchase outcome; do not assume it is safe.
    leakage_rows=[]
    for label, cols in [('all_features',list(X_train.columns)),('without_PageValues',[c for c in X_train.columns if c!='PageValues'])]:
        p_leak,_,_=make_preprocessor(X_train[cols])
        a=p_leak.fit_transform(X_train[cols]); b=p_leak.transform(X_val[cols])
        m=LogisticRegression(max_iter=2000,class_weight='balanced',random_state=RANDOM_STATE).fit(a,y_train)
        sc=m.predict_proba(b)[:,1]; pr=(sc>=0.5).astype(int)
        leakage_rows.append({'feature_set':label,**metrics(y_val,pr,sc)})
    pd.DataFrame(leakage_rows).to_csv(RESULTS_DIR/'experiment_pagevalues_leakage_check.csv',index=False)

    # Experiment 4: cross-validation hyperparameter tuning on training split only.
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=RANDOM_STATE)
    cv_preprocessor, _, _ = make_preprocessor(X_train)
    cv_pipeline = Pipeline([('preprocess', cv_preprocessor), ('knn', KNeighborsClassifier())])
    search=GridSearchCV(cv_pipeline, {'knn__n_neighbors':[5,7,9,11], 'knn__weights':['uniform','distance']},
                        scoring='f1', cv=cv, n_jobs=-1)
    search.fit(X_train,y_train)
    (RESULTS_DIR/'knn_tuning.json').write_text(json.dumps({'best_params':search.best_params_, 'best_cv_f1':float(search.best_score_)},indent=2))
    # Train-vs-validation learning capacity: shallow and deep trees (over/underfit illustration).
    fit_rows=[]
    for depth in (1,3,8,None):
        m=DecisionTreeClassifier(max_depth=depth,random_state=RANDOM_STATE,class_weight='balanced').fit(Xt,y_train)
        for split_name, arr, labels in [('train',Xt,y_train),('validation',Xv,y_val)]:
            pred=m.predict(arr)
            fit_rows.append({'max_depth':str(depth),'split':split_name,'accuracy':accuracy_score(labels,pred),
                             'f1':f1_score(labels,pred,zero_division=0)})
    pd.DataFrame(fit_rows).to_csv(RESULTS_DIR/'experiment_tree_depth.csv',index=False)

    # Experiment 5: robustness tests on copies of validation data (never alter original split).
    robust=[]
    rng=np.random.default_rng(RANDOM_STATE)
    for scenario, modified in [('clean_validation',X_val.copy()),('missing_5_percent',X_val.copy()),('numeric_noise',X_val.copy()),('numeric_distribution_shift',X_val.copy())]:
        if scenario=='missing_5_percent':
            for c in modified.columns:
                mask=rng.random(len(modified))<0.05
                modified.loc[mask,c]=np.nan
        elif scenario=='numeric_noise':
            for c in num_cols:
                sd=pd.to_numeric(X_train[c],errors='coerce').std()
                modified[c]=pd.to_numeric(modified[c],errors='coerce')+rng.normal(0,0.05*(sd if np.isfinite(sd) else 1),len(modified))
        elif scenario=='numeric_distribution_shift':
            for c in num_cols:
                sd=pd.to_numeric(X_train[c],errors='coerce').std()
                modified[c]=pd.to_numeric(modified[c],errors='coerce')+0.25*(sd if np.isfinite(sd) else 1)
        # Transform through the already fitted training preprocessor; imputer handles missing values.
        transformed=pre.transform(modified)
        scores=best_model.predict_proba(transformed)[:,1]
        preds=(scores>=best_threshold).astype(int)
        robust.append({'scenario':scenario,**metrics(y_val,preds,scores)})
    pd.DataFrame(robust).to_csv(RESULTS_DIR/'experiment_robustness.csv',index=False)

    # EDA plots and final model visual summaries.
    sns.set_theme(style='whitegrid')
    plt.figure(figsize=(6,4)); y.value_counts().sort_index().plot(kind='bar'); plt.xticks([0,1],['No purchase','Purchase'],rotation=0); plt.ylabel('Sessions'); plt.title('Target class distribution'); plt.tight_layout(); plt.savefig(RESULTS_DIR/'class_distribution.png',dpi=160); plt.close()
    plt.figure(figsize=(8,5)); plt.barh(val_results['model'],val_results['roc_auc']); plt.xlabel('ROC-AUC'); plt.title('Validation ROC-AUC by model'); plt.tight_layout(); plt.savefig(RESULTS_DIR/'model_comparison.png',dpi=160); plt.close()
    print('\nValidation model comparison:\n',val_results.to_string(index=False))
    print('\nFinal test metrics (one-time untouched test evaluation):\n',json.dumps(final_metrics,indent=2))
    print('\nAll outputs saved in:', RESULTS_DIR)

if __name__=='__main__': main()
