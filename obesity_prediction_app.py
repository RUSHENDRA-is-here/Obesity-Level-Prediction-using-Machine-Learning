import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier
import joblib
import sklearn
import xgboost
import sys

# Print library versions for debugging
print(f"Python version: {sys.version}")
print(f"scikit-learn version: {sklearn.__version__}")
print(f"XGBoost version: {xgboost.__version__}")

# Load the dataset
df = pd.read_csv('obesity.csv')

# Preprocessing: Convert Age, FCVC, and NCP to integer
df['Age'] = df['Age'].astype(int)
df['FCVC'] = df['FCVC'].astype(int)
df['NCP'] = df['NCP'].astype(int)

# Encode categorical variables
categorical_columns = ['Gender', 'family_history_with_overweight', 'FAVC', 'CAEC', 'SMOKE', 'SCC', 'CALC', 'MTRANS', 'NObeyesdad']
label_encoders = {}
for column in categorical_columns:
    le = LabelEncoder()
    df[column] = le.fit_transform(df[column])
    label_encoders[column] = le

# Save label encoders
joblib.dump(label_encoders, 'label_encoders.pkl')

# Separate features and target
X = df.drop('NObeyesdad', axis=1)
y = df['NObeyesdad']

# Scale numerical features
numerical_columns = ['Age', 'Height', 'Weight', 'FCVC', 'NCP', 'CH2O', 'FAF', 'TUE']
scaler = StandardScaler()
X[numerical_columns] = scaler.fit_transform(X[numerical_columns])

# Save scaler
joblib.dump(scaler, 'scaler.pkl')

# Train XGBoost model
model = XGBClassifier(eval_metric='mlogloss', random_state=42)
model.fit(X, y)

# Save the model using XGBoost's native save method
model.save_model('xgboost_obesity_model.json')

print("Model and preprocessors saved successfully.")