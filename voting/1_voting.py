from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

X,y=load_iris(return_X_y=True)
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.3,random_state=42)
lr=LogisticRegression(max_iter=1000)
dt=DecisionTreeClassifier(max_depth=5)
knn=KNeighborsClassifier(n_neighbors=5)

hard_voting_clf=VotingClassifier(estimators=[('lr',lr),('dt',dt),('knn',knn)],voting='hard')
soft_voting_clf=VotingClassifier(estimators=[('lr',lr),('dt',dt),('knn',knn)],voting='soft')
for clf,label in [(lr,'Logistic Regression'),
                  (dt,'Decision Tree'),
                  (knn,'K Nearest neighbour'),
                  (hard_voting_clf,'Hard Voting'),
                  (soft_voting_clf,'Soft Voting')]:
    clf.fit(X_train,y_train)
    y_pred=clf.predict(X_test)
    print(f'{label} Accuarcy : {accuracy_score(y_test,y_pred):.2f}')



