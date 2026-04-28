import pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

data=load_breast_cancer(as_frame=True)
df=data.frame; df.to_csv('week10_svm.csv',index=False)
df=pd.read_csv('week10_svm.csv')

plt.figure(); sns.countplot(x='target',data=df); plt.title('Class Count'); plt.show()
plt.figure(); sns.histplot(df.iloc[:,0],kde=True); plt.title('Feature Distribution'); plt.show()

X=df.drop('target',axis=1); y=df['target']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
sc=StandardScaler()
X_train=sc.fit_transform(X_train); X_test=sc.transform(X_test)

for k in ['linear','rbf','poly']:
    model=SVC(kernel=k)
    model.fit(X_train,y_train)
    pred=model.predict(X_test)
    print(k,'Accuracy:',accuracy_score(y_test,pred))

model=SVC(kernel='rbf'); model.fit(X_train,y_train)
pred=model.predict(X_test)
cm=confusion_matrix(y_test,pred)
ConfusionMatrixDisplay(cm).plot(); plt.show()