import pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

data=load_breast_cancer(as_frame=True)
df=data.frame; df.to_csv('week11_logreg.csv',index=False)
df=pd.read_csv('week11_logreg.csv')

plt.figure(); sns.countplot(x='target',data=df); plt.show()
plt.figure(); sns.heatmap(df.corr().iloc[:5,:5],annot=True); plt.show()

X=df.drop('target',axis=1); y=df['target']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
sc=StandardScaler()
X_train=sc.fit_transform(X_train); X_test=sc.transform(X_test)

model=LogisticRegression(C=1.0,penalty='l2',max_iter=500)
model.fit(X_train,y_train)
pred=model.predict(X_test)
print('Accuracy:',accuracy_score(y_test,pred))

cm=confusion_matrix(y_test,pred)
ConfusionMatrixDisplay(cm).plot(); plt.show()