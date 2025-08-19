import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier

X,y=make_classification(n_samples=300,n_features=2,n_informative=2,n_redundant=0,n_clusters_per_class=1,random_state=42)

x_min,x_max=X[:,0].min()-1,X[:,0].max()-1
y_min,y_max=X[:,1].min()-1,X[:,1].max()-1

xx,yy=np.meshgrid(np.arange(x_min,x_max,0.02),np.arange(y_min,y_max,0.02))

z=np.c_[xx.ravel(),yy.ravel()]
print(z)

tree=DecisionTreeClassifier()
tree.fit(X,y)
Z_tree=tree.predict(z).reshape(xx.shape)
print(Z_tree)

bagging=BaggingClassifier()
bagging.fit(X,y)
Z_tree_bagging=bagging.predict(z).reshape(xx.shape)
print(Z_tree_bagging)

fig,axes=plt.subplots(1,2,figsize=(12,5))
axes[0].contourf(xx,yy,Z_tree,alpha=0.4,cmap=plt.cm.coolwarm)
axes[0].scatter(X[:,0],X[:,1],c=y,edgecolor='k',cmap=plt.cm.coolwarm)
axes[0].set_title('Single Decision tree')

axes[1].contourf(xx,yy,Z_tree_bagging,alpha=0.4,cmap=plt.cm.coolwarm)
axes[1].scatter(X[:,0],X[:,1],c=y,edgecolor='k',cmap=plt.cm.coolwarm)
axes[1].set_title('Bagging with 25 trees')

plt.tight_layout()
plt.show()

