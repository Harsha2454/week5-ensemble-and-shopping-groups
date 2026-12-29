from pathlib import Path
import json
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, silhouette_score
OUT=Path(__file__).parent/"outputs"; OUT.mkdir(exist_ok=True)
SEED=42
def plot(X,lbl,title,file):
    plt.figure(figsize=(7,5)); plt.scatter(X[:,0],X[:,1],c=lbl,cmap="tab10",s=42,edgecolor="black",linewidth=.3)
    plt.title(title); plt.xlabel("Feature 1"); plt.ylabel("Feature 2"); plt.tight_layout(); plt.savefig(OUT/file,dpi=150); plt.close()
def report(X,lbl):
    lbl=np.asarray(lbl); valid=lbl!=-1; groups=set(lbl[valid].tolist()); sil=None
    if len(groups)>1 and valid.sum()>len(groups): sil=float(silhouette_score(X[valid],lbl[valid]))
    return {"clusters_excluding_noise":len(groups),"noise_points":int((lbl==-1).sum()),"silhouette_excluding_noise":sil,"labels":lbl.tolist()}
def main():
    rng=np.random.default_rng(SEED)
    # 30 synthetic visits/spending points
    visits=np.vstack([np.c_[rng.normal(2,.45,15),rng.normal(35,7,15)],np.c_[rng.normal(6,.55,15),rng.normal(105,12,15)]])
    vs=StandardScaler().fit_transform(visits)
    vk=KMeans(n_clusters=2,random_state=SEED,n_init=10).fit_predict(vs)
    vd=DBSCAN(eps=.55,min_samples=3).fit_predict(vs)
    vp=PCA(n_components=2).fit_transform(vs)
    pd.DataFrame(visits,columns=["visits_per_month","spending_units"]).to_csv(OUT/"visits_spending.csv",index=False)
    plot(vs,vk,"Visits and spending: K-means","visits_kmeans.png"); plot(vs,vd,"Visits and spending: DBSCAN","visits_dbscan.png"); plot(vp,vk,"Visits and spending: PCA","visits_pca.png")
    (OUT/"visits_report.json").write_text(json.dumps({"kmeans":report(vs,vk),"dbscan":report(vs,vd),"pca_variance":PCA(n_components=2).fit(vs).explained_variance_ratio_.tolist()},indent=2))
    # Iris tree and forest validation comparison
    iris=load_iris(); Xtr,Xdev,ytr,ydev=train_test_split(iris.data,iris.target,test_size=.25,random_state=SEED,stratify=iris.target)
    simple=[("Decision Tree",DecisionTreeClassifier(max_depth=3,random_state=SEED)),("Random Forest",RandomForestClassifier(n_estimators=150,random_state=SEED))]
    iris_rows=[]
    for name,m in simple:
        m.fit(Xtr,ytr); pr=m.predict(Xdev); iris_rows.append({"model":name,"dev_accuracy":accuracy_score(ydev,pr),"dev_macro_f1":f1_score(ydev,pr,average="macro")})
    pd.DataFrame(iris_rows).to_csv(OUT/"iris_tree_vs_forest.csv",index=False)
    # Compare four models with stratified development folds
    models=[("Decision Tree",DecisionTreeClassifier(max_depth=4,random_state=SEED)),("Random Forest",RandomForestClassifier(n_estimators=150,random_state=SEED)),("AdaBoost",AdaBoostClassifier(n_estimators=80,random_state=SEED)),("Gradient Boosting",GradientBoostingClassifier(n_estimators=80,learning_rate=.05,random_state=SEED))]
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED); rows=[]
    for name,m in models:
        s=cross_val_score(m,iris.data,iris.target,cv=cv,scoring="f1_macro")
        rows.append({"model":name,"mean_cv_macro_f1":float(s.mean()),"std_cv_macro_f1":float(s.std())})
    pd.DataFrame(rows).sort_values("mean_cv_macro_f1",ascending=False).to_csv(OUT/"ensemble_comparison.csv",index=False)
    # Separate shopping dataset, two features; scale before three clustering methods
    shop=np.vstack([rng.normal([2,25],[.45,5],(35,2)),rng.normal([5,70],[.6,8],(35,2)),rng.normal([8,40],[.5,6],(35,2))])
    ss=StandardScaler().fit_transform(shop)
    clusterers={"KMeans":KMeans(n_clusters=3,random_state=SEED,n_init=10),"Hierarchical":AgglomerativeClustering(n_clusters=3,linkage="ward"),"DBSCAN":DBSCAN(eps=.38,min_samples=4)}
    sr={}; pd.DataFrame(shop,columns=["shopping_visits","average_basket_value"]).to_csv(OUT/"shopping_data.csv",index=False)
    for name,m in clusterers.items():
        labels=m.fit_predict(ss); sr[name]=report(ss,labels); plot(ss,labels,"Shopping groups: "+name,"shopping_"+name.lower()+".png")
    sp=PCA(n_components=2).fit_transform(ss); plot(sp,clusterers["KMeans"].fit_predict(ss),"Shopping groups: PCA view","shopping_pca.png")
    sr["pca_variance"]=PCA(n_components=2).fit(ss).explained_variance_ratio_.tolist()
    (OUT/"shopping_report.json").write_text(json.dumps(sr,indent=2))
    print("30 visit/spending points generated.")
    print("KMeans clusters:",report(vs,vk)["clusters_excluding_noise"],"DBSCAN clusters:",report(vs,vd)["clusters_excluding_noise"],"DBSCAN noise:",report(vs,vd)["noise_points"])
    print("Iris tree/forest:",iris_rows)
    print("Four-model CV:",rows)
    print("Shopping cluster counts:",{k:v["clusters_excluding_noise"] for k,v in sr.items() if isinstance(v,dict) and "clusters_excluding_noise" in v})
    print("Interpretation: clusters are exploratory patterns, not proven customer categories.")
if __name__=="__main__": main()
