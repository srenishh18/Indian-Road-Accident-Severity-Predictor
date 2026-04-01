# ================================
# File: train_model.py
# Purpose: Train a model to predict Accident Severity
# ================================

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix
import pickle
import json

# ===== Load dataset =====
df = pd.read_csv("moreinfo.csv")

# ===== Define target =====
TARGET = "Accident Severity"

# Check target exists
if TARGET not in df.columns:
    raise KeyError(f"Target column '{TARGET}' not found in dataset. Available columns: {list(df.columns)}")

# ===== Split features & target =====
X = df.drop(columns=[TARGET])
y = df[TARGET]

# ===== Handle categorical columns =====
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
numeric_cols = X.select_dtypes(include=['number']).columns.tolist()

print(f"Found {len(numeric_cols)} numeric cols and {len(categorical_cols)} categorical cols")
print("Class distribution:\n", y.value_counts(normalize=True))

# ===== Define preprocessing =====
numeric_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
    # use sparse_output for newer sklearn, fall back to sparse if older
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer([
    ('num', numeric_pipeline, numeric_cols),
    ('cat', categorical_pipeline, categorical_cols)
])

# ===== Create model pipeline =====
rf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced', n_jobs=-1)

model = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', rf)
])

# ===== Split train/test =====
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

param_grid = {
    'classifier__n_estimators': [100, 200],
    'classifier__max_depth': [None, 10, 20],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(model, param_grid, cv=cv, scoring='f1_weighted', n_jobs=-1, verbose=1)

print("Training with GridSearchCV (this may take a bit)...")
grid.fit(X_train, y_train)

best = grid.best_estimator_
print(f"Best params: {grid.best_params_}")

# ===== Evaluate =====
y_pred = best.predict(X_test)
print("\n✅ Model trained successfully!")
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ===== Save model and metadata =====
with open("model_pipeline.pkl", "wb") as f:
    pickle.dump(best, f)

metadata = {
    'numeric_cols': numeric_cols,
    'categorical_cols': categorical_cols,
    'target': TARGET,
    'best_params': grid.best_params_
}
with open('model_metadata.json', 'w') as f:
    json.dump(metadata, f)

print("\n✅ Model and metadata saved as 'model_pipeline.pkl' and 'model_metadata.json'")

# ===== Feature importances (map back to original feature names) =====
def get_feature_names(col_transformer):
    # adapted to extract feature names from ColumnTransformer
    feature_names = []
    for name, transformer, cols in col_transformer.transformers:
        if name == 'remainder' and transformer == 'drop':
            continue
        if transformer == 'drop':
            continue
        if hasattr(transformer, 'named_steps') and 'onehot' in transformer.named_steps:
            ohe = transformer.named_steps['onehot']
            # get categories
            cats = ohe.get_feature_names_out(cols)
            feature_names.extend(list(cats))
        elif hasattr(transformer, 'get_feature_names_out'):
            names = transformer.get_feature_names_out(cols)
            feature_names.extend(list(names))
        else:
            feature_names.extend(cols)
    return feature_names

try:
    preproc = best.named_steps['preprocessor']
    classifier = best.named_steps['classifier']
    feat_names = get_feature_names(preproc)
    importances = classifier.feature_importances_
    if len(feat_names) == len(importances):
        feat_imp = sorted(zip(feat_names, importances), key=lambda x: x[1], reverse=True)
        print('\nTop 20 feature importances:')
        for fname, imp in feat_imp[:20]:
            print(f"- {fname}: {imp:.4f}")
        # save to metadata
        metadata['feature_importances'] = [{ 'feature': f, 'importance': float(i) } for f, i in feat_imp[:50]]
        with open('model_metadata.json', 'w') as f:
            json.dump(metadata, f)
except Exception as e:
    print('Could not compute feature importances:', e)
