from sklearn import datasets
import matplotlib.pyplot as plt
import numpy as np
from lda import LDA

data = datasets.load_iris()
X = data.data
y = data.target

plt.scatter(X[:, 0], X[:, 1], c =y, cmap = plt.cm.get_cmap('viridis', 3))
plt.show()

lda = LDA(2)
lda.fit(X, y)
X_projected = lda.transform(X)

x1 = X_projected[:, 0]
x2 = X_projected[:, 1]
plt.scatter(x1, x2, c=y, cmap = plt.cm.get_cmap('viridis', 3))
plt.xlabel("Linear discriminant 1")
plt.ylabel("Linear discriminant 2")
plt.colorbar()
plt.show()