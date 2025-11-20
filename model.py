import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import *
import joblib

df = pd.read_csv('train.csv')
df.head()

df = df.drop(['Name','Ticket','Cabin'], axis=1)
df = pd.get_dummies(df, columns=['Sex','Embarked'],drop_first=True)

df['Age'] = df['Age'].fillna(df['Age'].median())
if 'Embarked' in df.columns:
    mode_value = df['Embarked'].mode()[0]
    df['Embarked'].fillna(mode_value, inplace=True)
else:
    print("'Embarked' column not found")

x = df.drop('Survived', axis=1)
y = df['Survived']

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(x_train,y_train)

y_pred = model.predict(x_test)

accuracy = accuracy_score(y_test,y_pred)
precision = precision_score(y_test,y_pred)
recall = recall_score(y_test,y_pred)
f1 = f1_score(y_test,y_pred)

print(f"Accuracy: {accuracy}")
print(f"Precision: {precision}")
print(f"Recall: {recall}")
print(f"F1 Score: {f1}")

cm = confusion_matrix(y_test,y_pred)
sns.heatmap(cm, annot=True, fmt='d',cmap='Blues', xticklabels=['Not Survived','Survived'], yticklabels=['Not Survived','Survived'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()

fpr, tpr, thresholds = roc_curve(y_test, model.predict_proba(x_test)[:,1])
roc_auc = auc(fpr,tpr)

plt.figure(figsize=(8,6))
plt.plot(fpr,tpr, color='blue', label=f'ROC curve(area = {roc_auc:.2f})')
plt.plot([0,1],[0,1],color='gray', linestyle='--')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc = 'lower right')
plt.show()

joblib.dump(model,'model.pkl')
joblib.dump(x_train.columns, 'model_features.pkl')
print('Model saved as model.pkl')
