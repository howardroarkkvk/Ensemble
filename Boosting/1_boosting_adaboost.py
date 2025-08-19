import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from matplotlib.colors import ListedColormap

X=np.array([[1],[2],[3],[4],[5],[6]])
y=np.array([1,1,-1,-1,-1,1])




def next_pred(dt,X,y,w):
    print('Existing weights:',w)
    print('Actual y values are:',y)
    dt.fit(X,y,sample_weight=w)
    pred=dt.predict(X)
    print('Prediction y values are:',pred)
    if (y==pred).all():
        print('finally the predictions matched with the actual values')
        return 'weights of the model which matched predictions are',w
    else:
        pred_err_of_weight=np.sum(w*(pred!=y))/np.sum(w)
        print('Total prediction error of weights',pred_err_of_weight)
        alpha=0.5*np.log((1-pred_err_of_weight)/pred_err_of_weight)
        print('alpha value is :',alpha)
        print('applying alpha for each value of prediction ',np.exp(-alpha*(pred*y)))
        new_w=w*np.exp(-alpha*(pred*y))
        print(new_w)
        w2=new_w/sum(new_w)
        print('new weights are:',w2)
        return w2

w=np.ones(len(X))/len(X)
dt=DecisionTreeClassifier(max_depth=1)
dt.fit(X,y,sample_weight=w)
w=next_pred(dt,X,y,w)
for i in range(1,4):
    print('value of i is ')
    print('----------------------')
    dt=DecisionTreeClassifier(max_depth=1)
    dt.fit(X,y,sample_weight=w)
    w=next_pred(dt,X,y,w)

# Existing weights: [0.16666667 0.16666667 0.16666667 0.16666667 0.16666667 0.16666667]
# Actual y values are: [ 1  1 -1 -1 -1  1]
# Prediction y values are: [ 1  1 -1 -1 -1 -1]
# Total prediction error of weights 0.16666666666666669
# alpha value is : 0.8047189562170501
# applying alpha for each value of prediction  [0.4472136  0.4472136  0.4472136  0.4472136  0.4472136  2.23606798]
# [0.0745356 0.0745356 0.0745356 0.0745356 0.0745356 0.372678 ]
# new weights are: [0.1 0.1 0.1 0.1 0.1 0.5]
# value of i is
# ----------------------
# Existing weights: [0.1 0.1 0.1 0.1 0.1 0.5]
# Actual y values are: [ 1  1 -1 -1 -1  1]
# Prediction y values are: [-1 -1 -1 -1 -1  1]
# Total prediction error of weights 0.2
# alpha value is : 0.6931471805599453
# applying alpha for each value of prediction  [2.  2.  0.5 0.5 0.5 0.5]
# [0.2  0.2  0.05 0.05 0.05 0.25]
# new weights are: [0.25   0.25   0.0625 0.0625 0.0625 0.3125]
# value of i is
# ----------------------
# Existing weights: [0.25   0.25   0.0625 0.0625 0.0625 0.3125]
# Actual y values are: [ 1  1 -1 -1 -1  1]
# Prediction y values are: [1 1 1 1 1 1]
# Total prediction error of weights 0.1875
# alpha value is : 0.7331685343967135
# applying alpha for each value of prediction  [0.48038446 0.48038446 2.081666   2.081666   2.081666   0.48038446]
# [0.12009612 0.12009612 0.13010412 0.13010412 0.13010412 0.15012014]
# new weights are: [0.15384615 0.15384615 0.16666667 0.16666667 0.16666667 0.19230769]
# value of i is
# ----------------------
# Existing weights: [0.15384615 0.15384615 0.16666667 0.16666667 0.16666667 0.19230769]
# Actual y values are: [ 1  1 -1 -1 -1  1]
# Prediction y values are: [ 1  1 -1 -1 -1 -1]
# Total prediction error of weights 0.19230769230769226
# alpha value is : 0.7175422626446615
# applying alpha for each value of prediction  [0.48795004 0.48795004 0.48795004 0.48795004 0.48795004 2.04939015]
# [0.07506924 0.07506924 0.08132501 0.08132501 0.08132501 0.39411349]
# new weights are: [0.0952381 0.0952381 0.1031746 0.1031746 0.1031746 0.5      ]







