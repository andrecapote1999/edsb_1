"""Modelling pipeline taken from the project notebook (EDSB26_G2), chapters 2, 4 and 5."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA = Path(__file__).parent / "data" / "telco_churn.csv"
# Never used as predictors: identifier, target, and scores kept only as benchmarks
NOT_FEATURES = ["Customer ID", "Customer Status", "Churn Score", "CLTV"]
SELECTED_FE = ["log_tenure", "is_new_customer", "m2m_new", "has_referrals"]
WINNER = "Gradient Boosting calibrated + FE"


def load_data():
    # keep_default_na=False + explicit na_values: the text "None" in Offer must survive.
    # Internet Type stays empty for customers without internet, as in the notebook.
    df = pd.read_csv(DATA, keep_default_na=False, na_values=[""])
    df["Offer"] = df["Offer"].fillna("None")
    return df


def add_features(X):
    X = X.copy()
    is_new = X["Tenure in Months"] <= 12
    X["log_tenure"] = np.log1p(X["Tenure in Months"])
    X["is_new_customer"] = is_new.astype(int)
    X["m2m_new"] = ((X["Contract"] == "Month-to-Month") & is_new).astype(int)
    X["has_referrals"] = (X["Number of Referrals"] > 0).astype(int)
    return X


def make_preprocessor(Xa):
    num = Xa.select_dtypes(include="number").columns.tolist()
    cat = Xa.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer(
        [
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                              ("scaler", StandardScaler())]), num),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                              ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat),
        ]
    )


def monthly_revenue(df):
    return df["Total Charges"] / df["Tenure in Months"]


def topk_table(y_true, scores, fractions=(0.05, 0.10, 0.20)):
    d = pd.DataFrame({"y": np.asarray(y_true), "s": np.asarray(scores)}).sort_values(
        "s", ascending=False, kind="mergesort")
    total, base = d["y"].sum(), d["y"].mean()
    rows = []
    for f in fractions:
        n = int(np.ceil(f * len(d)))
        caught = int(d["y"].head(n).sum())
        rows.append({"Top %": f"{f:.0%}", "Customers": n, "Churners": caught,
                     "Precision": round(caught / n, 3), "Recall": round(caught / total, 3),
                     "Lift": round(caught / n / base, 2)})
    return pd.DataFrame(rows)


class ChurnProject:
    """Trains every candidate of chapter 4 and keeps the winner for scoring."""

    def __init__(self):
        df = load_data()
        self.df = df
        self.y = (df["Customer Status"] == "Churned").astype(int)
        X = df.drop(columns=NOT_FEATURES)
        self.features = X.columns.tolist()
        X_fe = add_features(X)

        X_dev, X_test, y_dev, y_test = train_test_split(
            X, self.y, test_size=0.20, random_state=42, stratify=self.y)
        X_train, X_val, y_train, y_val = train_test_split(
            X_dev, y_dev, test_size=0.25, random_state=42, stratify=y_dev)
        self.X_train, self.y_test = X_train, y_test
        self.test = df.loc[X_test.index]

        sets = {"original": (X_train, X_val), "fe": (X_fe.loc[X_train.index], X_fe.loc[X_val.index])}
        gb = lambda: HistGradientBoostingClassifier(random_state=42)
        calibrated = lambda: CalibratedClassifierCV(gb(), method="sigmoid", cv=5)
        candidates = {
            "Baseline (base rate)": ("original", DummyClassifier(strategy="prior")),
            "Logistic Regression": ("original", LogisticRegression(max_iter=2000)),
            "Logistic Regression + FE": ("fe", LogisticRegression(max_iter=2000)),
            "Decision Tree (depth 5) + FE": ("fe", DecisionTreeClassifier(max_depth=5, random_state=42)),
            "Random Forest + FE": ("fe", RandomForestClassifier(
                n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
                random_state=42, n_jobs=-1)),
            "Gradient Boosting": ("original", gb()),
            "Gradient Boosting + FE": ("fe", gb()),
            "Gradient Boosting calibrated": ("original", calibrated()),
            WINNER: ("fe", calibrated()),
        }
        rows = []
        for name, (fs, estimator) in candidates.items():
            Xtr, Xva = sets[fs]
            model = Pipeline([("preprocessor", make_preprocessor(Xtr)), ("model", estimator)]).fit(Xtr, y_train)
            p_tr, p_va = model.predict_proba(Xtr)[:, 1], model.predict_proba(Xva)[:, 1]
            rows.append({"Model": name,
                         "PR-AUC train": metrics.average_precision_score(y_train, p_tr),
                         "PR-AUC validation": metrics.average_precision_score(y_val, p_va),
                         "ROC-AUC validation": metrics.roc_auc_score(y_val, p_va),
                         "Log loss validation": metrics.log_loss(y_val, p_va)})
            if name == WINNER:
                self.model = model
        self.experiments = pd.DataFrame(rows).sort_values("PR-AUC validation", ascending=False).round(3)

        p = self.predict(X_test)
        self.p_test = p
        self.test_metrics = {
            "PR-AUC": metrics.average_precision_score(y_test, p),
            "ROC-AUC": metrics.roc_auc_score(y_test, p),
            "Precision (churned, 0.5)": metrics.precision_score(y_test, p >= 0.5),
            "Recall (churned, 0.5)": metrics.recall_score(y_test, p >= 0.5),
            "Log loss": metrics.log_loss(y_test, p),
            "Brier": metrics.brier_score_loss(y_test, p),
        }

    def predict(self, X):
        return self.model.predict_proba(add_features(X[self.features]))[:, 1]

    def score(self, df):
        """Churn probability, monthly revenue and expected value at risk for any customer table."""
        p = self.predict(df)
        rev = monthly_revenue(df).to_numpy()
        return pd.DataFrame({"Customer ID": df["Customer ID"].to_numpy(), "Churn probability": p,
                             "Avg monthly revenue ($)": rev, "Expected value at risk ($/month)": p * rev},
                            index=df.index)
