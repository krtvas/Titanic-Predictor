import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("--- Titanic Survival Prediction Program ---")

print("\n[Step 1/7] Loading the dataset...")
try:
    url = 'https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv'
    df = pd.read_csv(url)
    print("Dataset loaded successfully.")
    print(f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns.")
except Exception as e:
    print(f"Error loading data: {e}")
    exit()

print("\n[Step 2/7] Exploring the data...")
print("\nFirst 5 rows of the dataset:")
print(df.head())
print("\nDataset Info:")
df.info()
print("\nDescriptive Statistics:")
print(df.describe())
print("\nMissing Values Count:")
print(df.isnull().sum())
print("\nGenerating visualizations...")

plt.figure(figsize=(6, 4))
sns.countplot(x='Survived', data=df)
plt.title('Survival Count (0 = No, 1 = Yes)')
plt.show()

plt.figure(figsize=(6, 4))
sns.countplot(x='Survived', hue='Sex', data=df)
plt.title('Survival by Gender')
plt.show()

plt.figure(figsize=(6, 4))
sns.countplot(x='Survived', hue='Pclass', data=df)
plt.title('Survival by Passenger Class')
plt.show()

plt.figure(figsize=(10, 6))
sns.histplot(df['Age'].dropna(), bins=30, kde=True)
plt.title('Age Distribution of Passengers')
plt.show()


print("\n[Step 3/7] Cleaning and preparing the data...")

features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
target = 'Survived'

df_processed = df[features + [target]].copy()

age_imputer = SimpleImputer(strategy='median')
df_processed['Age'] = age_imputer.fit_transform(df_processed[['Age']]).ravel()

embarked_imputer = SimpleImputer(strategy='most_frequent')
df_processed['Embarked'] = embarked_imputer.fit_transform(df_processed[['Embarked']]).ravel()

print("\nMissing values after imputation:")
print(df_processed.isnull().sum())

df_processed['Sex'] = df_processed['Sex'].map({'male': 0, 'female': 1})
df_processed = pd.get_dummies(df_processed, columns=['Embarked'], drop_first=True)

print("\nData after converting categorical features:")
print(df_processed.head())


print("\n[Step 4/7] Splitting data into training and testing sets...")
X = df_processed.drop('Survived', axis=1)
y = df_processed['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


print("\n[Step 5/7] Training the models...")

print("\nTraining Logistic Regression model...")
log_reg = LogisticRegression(random_state=42)
log_reg.fit(X_train, y_train)
print("Logistic Regression model trained.")

print("\nTraining Random Forest model...")
random_forest = RandomForestClassifier(n_estimators=100, random_state=42)
random_forest.fit(X_train, y_train)
print("Random Forest model trained.")


print("\n[Step 6/7] Evaluating model performance...")

y_pred_log_reg = log_reg.predict(X_test)
y_pred_rf = random_forest.predict(X_test)

print("\n--- Logistic Regression Performance ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred_log_reg):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_log_reg))
print("\nConfusion Matrix:")
cm_log_reg = confusion_matrix(y_test, y_pred_log_reg)
sns.heatmap(cm_log_reg, annot=True, fmt='d', cmap='Blues')
plt.title('Logistic Regression Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

print("\n--- Random Forest Performance ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf))
print("\nConfusion Matrix:")
cm_rf = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens')
plt.title('Random Forest Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

print("\nEvaluation complete. The Random Forest model generally performs better.")


print("\n[Step 7/7] Making a prediction on a new passenger...")

passenger_rose = {'Pclass': 1, 'Sex': 'female', 'Age': 17, 'SibSp': 1, 'Parch': 1, 'Fare': 100, 'Embarked': 'C'}
passenger_jack = {'Pclass': 3, 'Sex': 'male', 'Age': 20, 'SibSp': 0, 'Parch': 0, 'Fare': 10, 'Embarked': 'S'}

def predict_survival(passenger_data, model, scaler, train_columns):
    df_passenger = pd.DataFrame([passenger_data])
    df_passenger['Sex'] = df_passenger['Sex'].map({'male': 0, 'female': 1})
    df_passenger = pd.get_dummies(df_passenger, columns=['Embarked'])
    df_passenger = df_passenger.reindex(columns=train_columns, fill_value=0)
    passenger_scaled = scaler.transform(df_passenger)
    prediction = model.predict(passenger_scaled)
    prediction_proba = model.predict_proba(passenger_scaled)
    return prediction[0], prediction_proba[0]

model_columns = X.columns
rose_survival, rose_proba = predict_survival(passenger_rose, random_forest, scaler, model_columns)
jack_survival, jack_proba = predict_survival(passenger_jack, random_forest, scaler, model_columns)

print("\n--- Final Prediction Results ---")
print(f"Prediction for 'Rose':")
print(f"  - Survived? {'Yes' if rose_survival == 1 else 'No'}")
print(f"  - Survival Probability: {rose_proba[1]*100:.2f}%")

print(f"\nPrediction for 'Jack':")
print(f"  - Survived? {'Yes' if jack_survival == 1 else 'No'}")
print(f"  - Survival Probability: {jack_proba[1]*100:.2f}%")

print("\n--- Program Finished ---")