import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

df = pd.read_csv('loan_approval_dataset.csv')
df.columns = df.columns.str.strip()
df = df.apply(lambda col: col.str.strip() if col.dtype == 'object' else col)

df_proc = df.copy()
df_proc.drop(columns=['loan_id'], inplace=True)

le_edu = LabelEncoder()
le_se = LabelEncoder()
le_ls = LabelEncoder()

df_proc['education'] = le_edu.fit_transform(df_proc['education'])
df_proc['self_employed'] = le_se.fit_transform(df_proc['self_employed'])
df_proc['loan_status'] = le_ls.fit_transform(df_proc['loan_status'])

df_proc['cibil_category'] = pd.cut(
    df_proc['cibil_score'].clip(301, 899),
    bins=[300, 500, 600, 700, 800, 900],
    labels=[1, 2, 3, 4, 5]
).astype(int)

df_proc.drop(columns=['cibil_score'], inplace=True)

df_proc['loan_to_income_ratio'] = df_proc['loan_amount'] / df_proc['income_annum']
df_proc['total_assets'] = (
    df_proc['residential_assets_value'] +
    df_proc['commercial_assets_value'] +
    df_proc['luxury_assets_value'] +
    df_proc['bank_asset_value']
)
df_proc['asset_to_loan_ratio'] = df_proc['total_assets'] / df_proc['loan_amount']

FEATURES = [
    'no_of_dependents', 'education', 'self_employed',
    'income_annum', 'loan_amount', 'loan_term',
    'cibil_category',
    'residential_assets_value', 'commercial_assets_value',
    'luxury_assets_value', 'bank_asset_value',
    'loan_to_income_ratio', 'total_assets', 'asset_to_loan_ratio'
]
TARGET = 'loan_status'

X = df_proc[FEATURES]
y = df_proc[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [8, 10, 12],
    'min_samples_split': [5, 10],
    'min_samples_leaf': [3, 5]
}

grid_search = GridSearchCV(
    RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1),
    param_grid, cv=5, scoring='roc_auc', n_jobs=-1, verbose=1
)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

print(f"Best Parameters: {grid_search.best_params_}")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
print(classification_report(y_test, y_pred, target_names=['Approved', 'Rejected']))

joblib.dump(best_model, 'model.pkl')
joblib.dump({
    'FEATURES': FEATURES,
    'le_edu_classes': le_edu.classes_.tolist(),
    'le_se_classes': le_se.classes_.tolist(),
    'le_ls_classes': le_ls.classes_.tolist(),
}, 'artifacts.pkl')

print("Model and artifacts saved successfully!")
