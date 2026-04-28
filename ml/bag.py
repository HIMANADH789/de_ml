import matplotlib.pyplot as plt, pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score

data=load_wine(as_frame=True)
df=data.frame
X=df.drop('target',axis=1); y=df['target']

plt.figure(); df['target'].value_counts().plot(kind='bar'); plt.title('Class Count'); plt.show()
plt.figure(); df.iloc[:,:4].boxplot(); plt.title('Feature Spread'); plt.show()

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

models={
'Bagging':BaggingClassifier(estimator=DecisionTreeClassifier(),n_estimators=50),
'Boosting':AdaBoostClassifier(n_estimators=50),
'RandomForest':RandomForestClassifier(n_estimators=100)
}
acc=[]
for name,m in models.items():
    m.fit(X_train,y_train)
    p=m.predict(X_test)
    a=accuracy_score(y_test,p)
    acc.append(a)
    print(name,a)

plt.figure(); plt.bar(models.keys(),acc); plt.title('Ensemble Accuracy'); plt.show()