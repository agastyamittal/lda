import numpy as np

class LDA:
    def __init__(self, n_components):
        self.n_components = n_components
        self.linear_discrims = None
        
    def fit(self, X, y):
        n_samples, n_features = X.shape
        class_labels = np.unique(y)
        overall_mean = np.mean(X, axis = 0)
        S_W = np.zeros((n_features, n_features))
        S_B = np.zeros((n_features, n_features))
        for c in class_labels:
            X_c = X[y==c]
            mean_c = np.mean(X_c, axis = 0)
            S_W += (X_c - mean_c).T.dot(X_c - mean_c)
            n_c = X_c.shape[0]
            mean_diff = (mean_c - overall_mean).reshape(n_features, 1)
            S_B = n_c * (mean_diff).dot(mean_diff.T)
        
        A = a = np.linalg.inv(S_W).dot(S_B)
        evals, evectors = np.linalg.eig(A)
        evectors = evectors.T
        i = np.argsort(abs(evals))[::-1]
        evals = evals[i]
        evectors = evectors[i]
        self.linear_discrims = evectors[0:self.n_components]
        
    def transform(self, X):
        return np.dot(X, self.linear_discrims.T)