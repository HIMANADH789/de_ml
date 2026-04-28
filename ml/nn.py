# Part A: Perceptron
import numpy as np, matplotlib.pyplot as plt, pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier

iris=load_iris(as_frame=True)
df=iris.frame
# Binary classes only
binary=df[df['target']!=2]
X=binary.iloc[:,:4]; y=binary['target']

plt.figure(); binary['target'].value_counts().plot(kind='bar'); plt.show()
plt.figure(); plt.scatter(X.iloc[:,0],X.iloc[:,1],c=y); plt.title('Binary Data'); plt.show()

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

p=Perceptron()
p.fit(X_train,y_train)
pred=p.predict(X_test)
print('Perceptron Accuracy:',accuracy_score(y_test,pred))
plt.figure(); plt.bar(['Accuracy'],[accuracy_score(y_test,pred)]); plt.show()

# Part B: Simple Neural Network
X=df.iloc[:,:4]; y=df['target']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

nn=MLPClassifier(hidden_layer_sizes=(8,),activation='relu',max_iter=1000)
nn.fit(X_train,y_train)
pred=nn.predict(X_test)
print('Neural Network Accuracy:',accuracy_score(y_test,pred))
plt.figure(); plt.bar(['NN Accuracy'],[accuracy_score(y_test,pred)]); plt.show()