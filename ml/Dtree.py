import pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score

iris=load_iris(as_frame=True)
df=iris.frame

plt.figure(); sns.countplot(x='target',data=df); plt.title('Class Count'); plt.show()
plt.figure(); sns.heatmap(df.corr(),annot=True,cmap='coolwarm'); plt.show()

X=df.iloc[:,:4]; y=df['target']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

model=DecisionTreeClassifier(criterion='entropy',random_state=42)
model.fit(X_train,y_train)
pred=model.predict(X_test)
print('Accuracy:',accuracy_score(y_test,pred))

sample=[[5.1,3.5,1.4,0.2]]
print('New Sample Prediction:',model.predict(sample))

plt.figure(figsize=(12,8)); plot_tree(model,filled=True); plt.show()