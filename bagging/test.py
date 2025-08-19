import numpy as np

# approach 1
rng=np.random.RandomState(42)
n=100
X=rng.randint(1,n,n)
X=np.sort(X)
print('Bootstrap samples')
print(X,X.shape)
x_uniq=np.unique(X)
print(x_uniq,x_uniq.shape)
oob_ids=np.setdiff1d(np.arange(n),x_uniq)
print('OOB samples')
print(oob_ids,oob_ids.shape)
print('------------------')

# Approach 2
rng_1=np.random.RandomState(43)
X_bootstrap=rng_1.choice(n,n,replace=True)
print(X_bootstrap,X_bootstrap.shape)
X_uniq=np.unique(X_bootstrap)
print(X_uniq,X_uniq.shape)
X_oob=np.setdiff1d(np.arange(n),X_uniq)
print(X_oob,X_oob.shape)

# [68 64 49 21 58 16 51 17 59 91 66 30 87 64 35 50 75 89 65 34 75 66 99  4
#  36 76 88 47 32 74 60 73 34 48 52 68 28 73  7 61 84 47 53 32  3 34 41 25
#  29 26 53 85 21 74 27 58  7 95 61 99 51 34 46 52 18 23  3 70 24 51  6 44
#  87 36 85 14 83 85 40 83 85 27 42 49 70 16 16 78 63 28 59 31 81 33  5 13
#   8 64 51 54] (100,)
# [ 3  4  5  6  7  8 13 14 16 17 18 21 23 24 25 26 27 28 29 30 31 32 33 34
#  35 36 40 41 42 44 46 47 48 49 50 51 52 53 54 58 59 60 61 63 64 65 66 68
#  70 73 74 75 76 78 81 83 84 85 87 88 89 91 95 99] (64,)
# [ 0  1  2  9 10 11 12 15 19 20 22 37 38 39 43 45 55 56 57 62 67 69 71 72
#  77 79 80 82 86 90 92 93 94 96 97 98] (36,)