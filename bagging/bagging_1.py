from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

X,y =load_iris(return_X_y=True)
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.3,random_state=42)

base_model=DecisionTreeClassifier()
base_model.fit(X_train,y_train)
bagging_model=BaggingClassifier(estimator=base_model,n_estimators=10,random_state=42)

bagging_model.fit(X_train,y_train)
y_pred=bagging_model.predict(X_test)

y_pred1=base_model.predict(X_test)
print('Accuracy score:',accuracy_score(y_test,y_pred))
print('Accuracy score using base model:',accuracy_score(y_test,y_pred1))
