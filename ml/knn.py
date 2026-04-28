import pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

iris=load_iris(as_frame=True)
df=iris.frame; df.to_csv('week6_iris.csv',index=False)
df=pd.read_csv('week6_iris.csv')

plt.figure(); sns.pairplot(df,hue='target'); plt.show()
plt.figure(); sns.boxplot(data=df.iloc[:,:4]); plt.title('Feature Spread'); plt.show()

X=df.iloc[:,:4]; y=df['target']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

model=KNeighborsClassifier(n_neighbors=3); model.fit(X_train,y_train)
pred=model.predict(X_test)
print('Accuracy:',accuracy_score(y_test,pred))

for a,p in zip(y_test.values,pred):
    print('Correct' if a==p else 'Incorrect', 'Actual:',a,'Pred:',p)

cm=confusion_matrix(y_test,pred)
ConfusionMatrixDisplay(cm).plot(); plt.show()