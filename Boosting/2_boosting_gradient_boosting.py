import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score
from matplotlib.colors import ListedColormap

X,y=make_classification(n_samples=300,n_features=2,n_informative=2,n_redundant=0,n_clusters_per_class=1,flip_y=0.1,random_state=42)
gb=GradientBoostingClassifier(n_estimators=10,learning_rate=0.1,max_depth=2,random_state=42)
gb.fit(X,y)
y_pred=gb.predict(X)
acc=accuracy_score(y,y_pred)
print(f'Training accuracy : {acc:.2f}')

x_min,x_max=X[:,0].min()-1,X[:,0].max()+1
y_min,y_max=X[:,1].min()-1,X[:,1].max()+1
xx,yy=np.meshgrid(np.linspace(x_min,x_max,300),np.linspace(y_min,y_max,300))
print(xx,yy)
z=np.c_[xx.ravel(),yy.ravel()]
print(z)
z_pred=gb.predict(z)
z_pred=z_pred.reshape(xx.shape)

plt.figure(figsize=(6,5))
cmap_bg=ListedColormap(["#F00BE1","#0D9304"])
cmap_pts=ListedColormap(['red','green'])
plt.contour(xx,yy,z_pred,cmap=cmap_bg,alpha=0.6)
plt.scatter(X[:,0],X[:,1],c=y,cmap=cmap_pts,edgecolors='k')
plt.title(f'Gradient Boosting decision boundary (Acc={acc:.2f})')
plt.show()

