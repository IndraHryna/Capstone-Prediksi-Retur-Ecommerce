import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class IQRCapper(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        X = np.asarray(X, float)
        q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
        self.lo_, self.hi_ = q1 - 1.5*(q3-q1), q3 + 1.5*(q3-q1)
        return self
    def transform(self, X):
        return np.clip(np.asarray(X, float), self.lo_, self.hi_)
