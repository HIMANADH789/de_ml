import matplotlib.pyplot as plt, seaborn as sns, pandas as pd
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

iris=load_iris(as_frame=True)
df=iris.frame
X=df.iloc[:,:4]; y=df['target']
X=StandardScaler().fit_transform(X)

plt.figure(); sns.boxplot(data=pd.DataFrame(X)); plt.title('Scaled Features'); plt.show()
plt.figure(); sns.heatmap(pd.DataFrame(X).corr(),annot=True); plt.show()

pca=PCA(n_components=2)
Xp=pca.fit_transform(X)
lda=LinearDiscriminantAnalysis(n_components=2)
Xl=lda.fit_transform(X,y)

plt.figure(); plt.scatter(Xp[:,0],Xp[:,1],c=y); plt.title('PCA'); plt.show()
plt.figure(); plt.scatter(Xl[:,0],Xl[:,1],c=y); plt.title('LDA'); plt.show()