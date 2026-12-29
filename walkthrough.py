import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
def gini(y):
    if len(y)==0: raise ValueError("Gini requires labels")
    _,c=np.unique(y,return_counts=True); p=c/c.sum()
    return float(1-(p*p).sum())
if __name__=="__main__":
    print("Balanced parent Gini:",gini(["A"]*4+["B"]*4))
    print("Two pure child leaves: weighted Gini=0; gain=0.5")
    print("3 positive, 1 negative Gini:",gini(["P","P","P","N"]))
    print("F1 (precision=.8, recall=.5):",round(2*.8*.5/1.3,3))
    s=MinMaxScaler().fit([[10],[50]])
    print("MinMax transform of 30:",s.transform([[30]])[0,0])
    a=[10,20,30]; p=[12,18,36]
    print("Regression MAE/MSE/RMSE:",mean_absolute_error(a,p),mean_squared_error(a,p),mean_squared_error(a,p)**.5)
    print("Overfit pattern: train=1.00, validation=.70 indicates a generalization gap.")
