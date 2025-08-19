import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

X,y=make_classification(n_samples=400,n_features=2,n_informative=2,n_redundant=0,n_clusters_per_class=1,random_state=0)
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.4,random_state=42)
B=350
probs=np.zeros((B,X_test.shape[0]))
# print(probs,probs.shape)

for i in range(B): # B=350 , for 350 trees it creates different tree and predicts the values....we are storing the probability of class 1 , in an np.array which is initially formed with 0's
    idx=np.random.choice(len(X_train),size=len(X_train),replace=True) # 1st parameter is the np.arange(value we give in 1st parameter),size = size of the output , it creates the bootstrap dataset if replace=True...
    # print(bstrap,bstrap.shape)
    xb,yb=X_train[idx],y_train[idx]
    clf=DecisionTreeClassifier(random_state=i)
    clf.fit(xb,yb)
    probs[i]=clf.predict_proba(X_test)[:,1] # predict proba generally gives the output of n classes what is the probability that the output is of that particular class..
print(probs,probs.shape)

# print(probs[[1,2,3,4,5]].mean(axis=0))
k_values=[1,5,10,25,50,100,200]
R=300
mean_variances=[]

rng=np.random.default_rng(42)
for k in k_values:
    ensemble_preds=np.zeros((R,X_test.shape[0])) # 300,160...
    for r in range(R):
        picks=rng.choice(B,size=k,replace=True)
        ensemble_preds[r]=probs[picks].mean(axis=0)
    # print(ensemble_preds,ensemble_preds.shape)    
    var_across_ensembles=ensemble_preds.var(axis=0,ddof=0)
    mean_variances.append(var_across_ensembles.mean())    
print(mean_variances)

df=pd.DataFrame({'ensemble_size_k':k_values,
              'mean_prediction_variance_across_test_samples':mean_variances})
print(df)

plt.figure(figsize=(7,4.5))
plt.plot(df['ensemble_size_k'],df['mean_prediction_variance_across_test_samples'],marker='o')
plt.xscale('log')
plt.yscale('log')
plt.xlabel('Ensemble size k (log scale)')
plt.ylabel('Mean prediction variance (log scale)')
plt.title('How prediction variance decreases with bagging ensemble size')
plt.grid(True,which='both',ls='--',linewidth=0.4)
plt.tight_layout()
plt.show()

#    ensemble_size_k  mean_prediction_variance_across_test_samples
# 0                1                                      0.071941
# 1                5                                      0.014566
# 2               10                                      0.007398
# 3               25                                      0.002937
# 4               50                                      0.001471
# 5              100                                      0.000736
# 6              200                                      0.000377