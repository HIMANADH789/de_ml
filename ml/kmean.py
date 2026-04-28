import matplotlib.pyplot as plt, pandas as pd, scipy.cluster.hierarchy as sch
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering

iris=load_iris(as_frame=True)
df=iris.frame
X=df.iloc[:,:4]
X=StandardScaler().fit_transform(X)
Xp=PCA(n_components=2).fit_transform(X)

plt.figure(); plt.scatter(Xp[:,0],Xp[:,1]); plt.title('PCA Data'); plt.show()

wcss=[]
for i in range(1,11):
    km=KMeans(n_clusters=i,random_state=42,n_init=10)
    km.fit(Xp)
    wcss.append(km.inertia_)
plt.figure(); plt.plot(range(1,11),wcss,marker='o'); plt.title('Elbow Method'); plt.show()

km=KMeans(n_clusters=3,random_state=42,n_init=10)
labels=km.fit_predict(Xp)
plt.figure(); plt.scatter(Xp[:,0],Xp[:,1],c=labels); plt.title('KMeans Clusters'); plt.show()

plt.figure(figsize=(8,5)); sch.dendrogram(sch.linkage(Xp,method='ward')); plt.title('Dendrogram'); plt.show()
agg=AgglomerativeClustering(n_clusters=3)
h=agg.fit_predict(Xp)
plt.figure(); plt.scatter(Xp[:,0],Xp[:,1],c=h); plt.title('Hierarchical Clusters'); plt.show()