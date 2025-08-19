from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import StackingClassifier

X,y=load_iris(return_X_y=True)
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.3,random_state=42)

base_learners=[('lr',LogisticRegression(max_iter=1000)),
               ('dt',DecisionTreeClassifier(max_depth=5)),
               ('knn',KNeighborsClassifier(n_neighbors=5))]

metalearner=LogisticRegression()

stacking_clf=StackingClassifier(estimators=base_learners,final_estimator=metalearner,cv=5)
stacking_clf.fit(X_train,y_train)

y_pred=stacking_clf.predict(X_test)
print(f'Accuracy score ',accuracy_score(y_test,y_pred))