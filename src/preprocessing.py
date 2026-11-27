import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class IQRCapper(BaseEstimator, TransformerMixin):
    """Caps outliers with the IQR rule. Fences are learned on train only."""

    def __init__(self, factor=1.5):
        self.factor = factor

    def fit(self, X, y=None):
        if hasattr(X, 'columns'):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        X = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.factor * iqr
        self.upper_ = q3 + self.factor * iqr
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = self.feature_names_in_
        return np.asarray(input_features, dtype=object)


from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler

NUM_COLS = ['Age', 'Year_of_Study', 'Sleep_Hours', 'Study_Hours_Per_Week', 'GPA',
            'Social_Media_Hours', 'Screen_Time_Hours', 'Financial_Stress',
            'Family_Support', 'Attendance_Rate']
ORD_COLS = ['Physical_Activity', 'Diet_Quality']
BIN_COLS = ['Part_Time_Job', 'Previous_Mental_Health_History']
NOM_COLS = ['Gender']


def build_preprocessor():
    """Full preprocessing: imputation, capping, encoding, scaling."""
    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('capper', IQRCapper(factor=1.5)),
        ('scaler', StandardScaler())])
    ord_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OrdinalEncoder(categories=[['Low', 'Moderate', 'High'],
                                               ['Poor', 'Average', 'Good']]))])
    bin_enc = OrdinalEncoder(categories=[['No', 'Yes'], ['No', 'Yes']])
    nom_enc = OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False)
    pre = ColumnTransformer(
        [('num', num_pipe, NUM_COLS),
         ('ord', ord_pipe, ORD_COLS),
         ('bin', bin_enc, BIN_COLS),
         ('nom', nom_enc, NOM_COLS)],
        verbose_feature_names_out=False)
    pre.set_output(transform='pandas')
    return pre


