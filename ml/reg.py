import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load data and create CSV
X, y = load_diabetes(return_X_y=True, as_frame=True)
df = X.copy(); df['target']=y; df.to_csv('week5_regression.csv', index=False)
df = pd.read_csv('week5_regression.csv')

# Preprocessing plots
plt.figure(); sns.histplot(df['target'], kde=True); plt.title('Target Distribution'); plt.show()
plt.figure(); sns.scatterplot(x=df.iloc[:,0], y=df['target']); plt.title('Feature vs Target'); plt.show()

# Split
X=df.drop('target',axis=1); y=df['target']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

# Train
model=LinearRegression(); model.fit(X_train,y_train)
pred=model.predict(X_test)

# Metrics
print('MSE:',mean_squared_error(y_test,pred))
print('R2:',r2_score(y_test,pred))

plt.figure(); plt.scatter(y_test,pred); plt.xlabel('Actual'); plt.ylabel('Predicted'); plt.title('Actual vs Predicted'); plt.show()