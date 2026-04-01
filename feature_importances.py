import pickle
import json
import numpy as np
from pathlib import Path

MODEL_PATH = Path('model_pipeline.pkl')
METADATA_PATH = Path('model_metadata.json')

with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)

# Try to find preprocessor and classifier
preprocessor = None
classifier = None
if hasattr(model, 'named_steps'):
    preprocessor = model.named_steps.get('preprocessor', None)
    classifier = model.named_steps.get('classifier', None)
else:
    # If pipeline not found, maybe it's the estimator directly
    classifier = model

if preprocessor is None:
    # try attribute 'preprocessor' directly
    preprocessor = getattr(model, 'preprocessor_', None)

if classifier is None:
    raise SystemExit('Could not locate classifier in pipeline')

# Helper to extract feature names
def get_feature_names_from_column_transformer(ct):
    feature_names = []
    try:
        # column transformer has .transformers_
        for name, transformer, cols in ct.transformers_:
            if name == 'remainder' and transformer == 'drop':
                continue
            if transformer == 'drop':
                continue
            # cols can be slice or list
            if isinstance(cols, (list, tuple)):
                col_list = list(cols)
            else:
                try:
                    col_list = list(cols)
                except Exception:
                    col_list = [cols]
            # If transformer is a pipeline, get the last step
            trans = transformer
            if hasattr(transformer, 'named_steps'):
                # pipeline
                # try to find an OneHotEncoder named 'onehot' or last step
                if 'onehot' in transformer.named_steps:
                    ohe = transformer.named_steps['onehot']
                    try:
                        names = list(ohe.get_feature_names_out(col_list))
                        feature_names.extend(names)
                        continue
                    except Exception:
                        pass
                # try last estimator
                last = list(transformer.named_steps.items())[-1][1]
                if hasattr(last, 'get_feature_names_out'):
                    try:
                        names = list(last.get_feature_names_out(col_list))
                        feature_names.extend(names)
                        continue
                    except Exception:
                        pass
                # fallback: use the original column names
                feature_names.extend(col_list)
                continue
            # If transformer is OneHotEncoder directly
            if hasattr(transformer, 'get_feature_names_out'):
                try:
                    names = list(transformer.get_feature_names_out(col_list))
                    feature_names.extend(names)
                    continue
                except Exception:
                    pass
            # default
            feature_names.extend(col_list)
    except Exception as e:
        raise
    return feature_names

feat_names = None
try:
    feat_names = get_feature_names_from_column_transformer(preprocessor)
except Exception as e:
    print('Failed to extract feature names from ColumnTransformer:', e)

# Fallback: try to use feature_names_in_ from pipeline
if not feat_names:
    try:
        feat_names = list(preprocessor.feature_names_in_)
    except Exception:
        feat_names = None

# If still missing, try to read metadata
if not feat_names and METADATA_PATH.exists():
    try:
        with open(METADATA_PATH, 'r') as f:
            md = json.load(f)
        feat_names = md.get('numeric_cols', []) + md.get('categorical_cols', [])
    except Exception:
        feat_names = None

if not feat_names:
    raise SystemExit('Could not determine feature names for the model')

# Now get importances
if hasattr(classifier, 'feature_importances_'):
    importances = classifier.feature_importances_
    if len(importances) != len(feat_names):
        print('Warning: number of importances does not match number of feature names')
    # pad/truncate to match
    L = min(len(importances), len(feat_names))
    pairs = list(zip(feat_names[:L], importances[:L]))
    pairs = sorted(pairs, key=lambda x: x[1], reverse=True)
    print('\nTop 30 feature importances:')
    for name, imp in pairs[:30]:
        print(f'- {name}: {imp:.4f}')
    # Save to metadata
    md = {}
    if METADATA_PATH.exists():
        try:
            with open(METADATA_PATH, 'r') as f:
                md = json.load(f)
        except Exception:
            md = {}
    md['feature_importances'] = [{ 'feature': f, 'importance': float(i) } for f, i in pairs[:100]]
    with open(METADATA_PATH, 'w') as f:
        json.dump(md, f, indent=2)
    print('\nSaved top feature importances to', METADATA_PATH)
else:
    print('Classifier has no feature_importances_ attribute')
