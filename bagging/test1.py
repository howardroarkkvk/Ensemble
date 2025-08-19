import numpy as np

x=np.array([[1,2,3,4,5],[2,3,4,5,6]])
var=x.var(axis=0,ddof=0)
print(var)
var_mean=var.mean()
print(var_mean)