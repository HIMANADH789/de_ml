import pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

wine=load_wine(as_frame=True)
df=wine.frame; df.to_csv('week9_nb.csv',index=False)
df=pd.read_csv('week9_nb.csv')

plt.figure(); sns.countplot(x='target',data=df); plt.show()
plt.figure(); sns.histplot(df.iloc[:,0],kde=True); plt.show()

X=df.drop('target',axis=1); y=df['target']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

model=GaussianNB(); model.fit(X_train,y_train)
pred=model.predict(X_test)
print('Accuracy:',accuracy_score(y_test,pred))

cm=confusion_matrix(y_test,pred)
ConfusionMatrixDisplay(cm).plot(); plt.show()