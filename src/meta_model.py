# src/meta_model.py
import pandas as pd
from typing import List
from joblib import dump, load

def train_meta_classifier(df: pd.DataFrame, out_path: str):
    """
    Обучает классификатор accept/reject.
    Пытаемся использовать LightGBM; если не установлен — используем GradientBoostingClassifier.
    """
    feat_cols = [c for c in df.columns if c not in ("y_accept","true_cls","image_path")]
    X = df[feat_cols].values
    y = df["y_accept"].values

    try:
        from lightgbm import LGBMClassifier
        clf = LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=-1,
            num_leaves=63,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=42
        )
    except Exception:
        from sklearn.ensemble import GradientBoostingClassifier
        clf = GradientBoostingClassifier(random_state=42)

    clf.fit(X, y)
    dump({"model": clf, "feat_cols": feat_cols}, out_path)

def load_meta(out_path: str):
    return load(out_path)

def predict_accept_proba(model_bundle, df: pd.DataFrame):
    X = df[model_bundle["feat_cols"]].values
    clf = model_bundle["model"]
    if hasattr(clf, "predict_proba"):
        p = clf.predict_proba(X)[:,1]
    else:
        # Скиллёрн GBClassifier поддерживает predict_proba, но на всякий случай:
        from sklearn.preprocessing import MinMaxScaler
        s = clf.decision_function(X)
        p = MinMaxScaler().fit_transform(s.reshape(-1,1)).ravel()
    return p
