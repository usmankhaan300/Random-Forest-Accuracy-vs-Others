
import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
df = pd.read_csv('heart.csv')

rf = RandomForestClassifier(max_samples=75, random_state=42)
gb = GradientBoostingClassifier()
sv = SVC()
lr = LogisticRegression()
X = df.iloc[:,0:-1]
Y = df.iloc[:,-1]
X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size=0.2, random_state=42)
rf.fit(X_train, Y_train)
Y_pred = rf.predict(X_test)
print('Random Forest Accuracy',accuracy_score(Y_test, Y_pred))
gb.fit(X_train,Y_train)
Y_pred1 = gb.predict(X_test)
print('Gradent accuracy',accuracy_score(Y_pred1,Y_test))
sv.fit(X_train,Y_train)
Y_pred2 = sv.predict(X_test)
print('SVM',accuracy_score(Y_pred2,Y_test))
lr.fit(X_train,Y_train)
Y_pred3 = lr.predict(X_test)
print('Logistic Regression',accuracy_score(Y_pred3,Y_test))