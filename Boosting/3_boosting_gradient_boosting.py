import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from matplotlib.colors import ListedColormap

X=np.array([[1],[2],[3],[4]])
y=np.array([[0],[0],[1],[1]])
plt.figure(figsize=(10,7))
plt.scatter(X,y)
step0=np.mean(y)
print(step0)
predictions=np.ones((4,1))*step0
print(predictions)
expected_values=y
alpha=0.1
plt.scatter(X,predictions)
def next_pred(y,prev_predictions,alpha):
    residuals=y-prev_predictions
    print('the residuals are :\n',residuals)
    predictions=prev_predictions+alpha*residuals
    return predictions

for i in range(1,50):
    predictions=next_pred(expected_values,predictions,0.5)
    print(f'for prediction {i} the predictions are: :\n {predictions}')
    print('------------------------------------')
    plt.scatter(X,predictions)



plt.show()