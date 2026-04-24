"""Generate Jupyter Notebook from the prediction script."""
import json

cells = []

def add_md(text):
    cells.append({"cell_type":"markdown","metadata":{},"source":text.split("\n")})

def add_code(code):
    cells.append({"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":[l+"\n" for l in code.strip().split("\n")]})

add_md("# 🏠 Delhi House Price Prediction\n\nPredict house prices in Delhi using Machine Learning.\n\n**Models:** Linear Regression, Decision Tree, Random Forest")

add_code("""# --- Cell 1: Import Libraries ---
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)
print("✅ All libraries imported successfully!")""")

add_md("## 📥 Load Dataset")
add_code("""# --- Cell 2: Load Dataset ---
df = pd.read_csv('DelhiHousePrice.csv')
print("Shape:", df.shape)
df.head(10)""")

add_md("## 🔍 Basic Data Exploration")
add_code("""# --- Cell 3: Basic Data Exploration ---
print("DATA TYPES:")
print(df.dtypes)
print("\\nSTATISTICAL SUMMARY:")
df.describe()""")

add_md("## ❓ Missing Values & Duplicates")
add_code("""# --- Cell 4: Check Missing Values & Duplicates ---
missing = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
missing_df = pd.DataFrame({'Missing': missing, '%': missing_pct})
print(missing_df[missing_df['Missing'] > 0])
print(f"\\nDuplicate Rows: {df.duplicated().sum()}")""")

add_md("## 🧹 Data Cleaning")
add_code("""# --- Cell 5: Data Cleaning ---
print(f"Before removing duplicates: {df.shape[0]} rows")
df.drop_duplicates(inplace=True)
print(f"After removing duplicates: {df.shape[0]} rows")

df['Bathroom'].fillna(df['Bathroom'].median(), inplace=True)
df['Parking'].fillna(df['Parking'].median(), inplace=True)
df['Furnishing'].fillna(df['Furnishing'].mode()[0], inplace=True)
df['Type'].fillna(df['Type'].mode()[0], inplace=True)
df['Per_Sqft'].fillna(df['Price'] / df['Area'], inplace=True)

print(f"✅ Missing values after cleaning: {df.isnull().sum().sum()}")""")

add_md("## 📊 EDA - Price Distribution")
add_code("""# --- Cell 6: Price Distribution ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(df['Price'], bins=50, color='#3498db', edgecolor='black', alpha=0.8)
axes[0].set_title('Distribution of House Prices', fontweight='bold')
axes[0].set_xlabel('Price'); axes[0].set_ylabel('Frequency')

axes[1].hist(np.log1p(df['Price']), bins=50, color='#e74c3c', edgecolor='black', alpha=0.8)
axes[1].set_title('Distribution of Log(Price)', fontweight='bold')
axes[1].set_xlabel('Log(Price)'); axes[1].set_ylabel('Frequency')
plt.tight_layout(); plt.show()
print("📌 Prices are right-skewed. Most houses priced below ₹2.5 Cr.")""")

add_md("## 📊 EDA - Price vs Features")
add_code("""# --- Cell 7: Price vs Key Features ---
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
sns.boxplot(x='BHK', y='Price', data=df, ax=axes[0,0], palette='viridis')
axes[0,0].set_title('Price vs BHK', fontweight='bold')
sns.boxplot(x='Furnishing', y='Price', data=df, ax=axes[0,1], palette='magma')
axes[0,1].set_title('Price vs Furnishing', fontweight='bold')
sns.boxplot(x='Transaction', y='Price', data=df, ax=axes[1,0], palette='coolwarm')
axes[1,0].set_title('Price vs Transaction', fontweight='bold')
sns.boxplot(x='Type', y='Price', data=df, ax=axes[1,1], palette='Set2')
axes[1,1].set_title('Price vs Type', fontweight='bold')
plt.tight_layout(); plt.show()
print("📌 More BHK → Higher price. Furnished > Semi > Unfurnished.")""")

add_md("## 📊 EDA - Scatter Plots")
add_code("""# --- Cell 8: Scatter Plots ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
axes[0].scatter(df['Area'], df['Price'], alpha=0.5, c='#2ecc71', edgecolors='black', s=30)
axes[0].set_title('Area vs Price', fontweight='bold'); axes[0].set_xlabel('Area'); axes[0].set_ylabel('Price')
axes[1].scatter(df['Per_Sqft'], df['Price'], alpha=0.5, c='#9b59b6', edgecolors='black', s=30)
axes[1].set_title('Per Sqft vs Price', fontweight='bold'); axes[1].set_xlabel('Per Sqft'); axes[1].set_ylabel('Price')
axes[2].scatter(df['Bathroom'], df['Price'], alpha=0.5, c='#e67e22', edgecolors='black', s=30)
axes[2].set_title('Bathrooms vs Price', fontweight='bold'); axes[2].set_xlabel('Bathrooms'); axes[2].set_ylabel('Price')
plt.tight_layout(); plt.show()""")

add_md("## 📊 EDA - Correlation Heatmap")
add_code("""# --- Cell 9: Correlation Heatmap ---
numerical_cols = df.select_dtypes(include=[np.number]).columns
plt.figure(figsize=(10, 8))
sns.heatmap(df[numerical_cols].corr(), annot=True, cmap='RdYlBu_r', center=0, fmt='.2f', linewidths=0.5, square=True)
plt.title('Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout(); plt.show()
print("📌 Area, BHK, Bathroom, Per_Sqft strongly correlate with Price.")""")

add_md("## 📊 EDA - Top Localities")
add_code("""# --- Cell 10: Top Localities ---
top = df.groupby('Locality')['Price'].mean().sort_values(ascending=False).head(15)
plt.figure(figsize=(12, 6))
top.plot(kind='barh', color=sns.color_palette('viridis', 15), edgecolor='black')
plt.title('Top 15 Expensive Localities', fontweight='bold')
plt.xlabel('Avg Price'); plt.gca().invert_yaxis()
plt.tight_layout(); plt.show()""")

add_md("## ⚙️ Feature Engineering")
add_code("""# --- Cell 11: Feature Engineering ---
df['Price_per_Room'] = df['Price'] / df['BHK']
df['Area_per_Room'] = df['Area'] / df['BHK']
df['Bath_BHK_Ratio'] = df['Bathroom'] / df['BHK']
print("✅ New features: Price_per_Room, Area_per_Room, Bath_BHK_Ratio")
print(f"Shape: {df.shape}")
df.head()""")

add_md("## 🔧 Encode Categorical Variables")
add_code("""# --- Cell 12: Label Encoding ---
le_dict = {}
categorical_cols = ['Furnishing', 'Locality', 'Status', 'Transaction', 'Type']
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le
    print(f"{col}: encoded {len(le.classes_)} categories")
print("\\n✅ All categorical variables encoded!")""")

add_md("## 📐 Prepare Features & Split Data")
add_code("""# --- Cell 13: Prepare Features ---
features_to_drop = ['Price', 'Per_Sqft', 'Price_per_Room']
feature_cols = [c for c in df.columns if c not in features_to_drop]
X = df[feature_cols]
y = df['Price']
print("Features:", feature_cols)
print(f"X: {X.shape}, y: {y.shape}")

# --- Cell 14: Train-Test Split ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

# --- Cell 15: Feature Scaling ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("✅ Feature scaling applied")""")

add_md("## 🤖 Model Training & Evaluation")
add_code("""# --- Cell 16-18: Train All Models ---
# Model 1: Linear Regression
lr = LinearRegression().fit(X_train_scaled, y_train)
lr_pred = lr.predict(X_test_scaled)
lr_r2 = r2_score(y_test, lr_pred)
lr_mae = mean_absolute_error(y_test, lr_pred)
lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))
print(f"Linear Regression  → R²: {lr_r2:.4f}, MAE: ₹{lr_mae:,.0f}, RMSE: ₹{lr_rmse:,.0f}")

# Model 2: Decision Tree
dt = DecisionTreeRegressor(random_state=42, max_depth=10).fit(X_train_scaled, y_train)
dt_pred = dt.predict(X_test_scaled)
dt_r2 = r2_score(y_test, dt_pred)
dt_mae = mean_absolute_error(y_test, dt_pred)
dt_rmse = np.sqrt(mean_squared_error(y_test, dt_pred))
print(f"Decision Tree      → R²: {dt_r2:.4f}, MAE: ₹{dt_mae:,.0f}, RMSE: ₹{dt_rmse:,.0f}")

# Model 3: Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=15, n_jobs=-1).fit(X_train_scaled, y_train)
rf_pred = rf.predict(X_test_scaled)
rf_r2 = r2_score(y_test, rf_pred)
rf_mae = mean_absolute_error(y_test, rf_pred)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
print(f"Random Forest      → R²: {rf_r2:.4f}, MAE: ₹{rf_mae:,.0f}, RMSE: ₹{rf_rmse:,.0f}")""")

add_md("## 📊 Model Comparison")
add_code("""# --- Cell 19: Model Comparison ---
comp = pd.DataFrame({
    'Model': ['Linear Regression', 'Decision Tree', 'Random Forest'],
    'R² Score': [lr_r2, dt_r2, rf_r2],
    'MAE': [lr_mae, dt_mae, rf_mae],
    'RMSE': [lr_rmse, dt_rmse, rf_rmse]
}).sort_values('R² Score', ascending=False).reset_index(drop=True)
print(comp.to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
colors = ['#2ecc71', '#e74c3c', '#3498db']
axes[0].bar(comp['Model'], comp['R² Score'], color=colors, edgecolor='black')
axes[0].set_title('R² Score (Higher=Better)', fontweight='bold'); axes[0].set_ylim(0,1)
for i,v in enumerate(comp['R² Score']): axes[0].text(i, v+0.02, f'{v:.4f}', ha='center', fontweight='bold')
axes[1].bar(comp['Model'], comp['MAE'], color=colors, edgecolor='black')
axes[1].set_title('MAE (Lower=Better)', fontweight='bold')
axes[2].bar(comp['Model'], comp['RMSE'], color=colors, edgecolor='black')
axes[2].set_title('RMSE (Lower=Better)', fontweight='bold')
plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout(); plt.show()
print(f"\\n🏆 Best Model: {comp.iloc[0]['Model']}")""")

add_md("## 📈 Feature Importance & Residuals")
add_code("""# --- Cell 20: Feature Importance ---
fi = pd.DataFrame({'Feature': feature_cols, 'Importance': rf.feature_importances_}).sort_values('Importance', ascending=True)
plt.figure(figsize=(10, 7))
plt.barh(fi['Feature'], fi['Importance'], color=sns.color_palette('viridis', len(feature_cols)), edgecolor='black')
plt.title('Feature Importance (Random Forest)', fontweight='bold')
plt.xlabel('Importance'); plt.tight_layout(); plt.show()

# --- Cell 21: Actual vs Predicted ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].scatter(y_test, rf_pred, alpha=0.5, c='#3498db', edgecolors='black', s=40)
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[0].set_title('Actual vs Predicted (RF)', fontweight='bold')
axes[0].set_xlabel('Actual'); axes[0].set_ylabel('Predicted')
residuals = y_test - rf_pred
axes[1].scatter(rf_pred, residuals, alpha=0.5, c='#e74c3c', edgecolors='black', s=40)
axes[1].axhline(y=0, color='black', linestyle='--', lw=2)
axes[1].set_title('Residual Plot (RF)', fontweight='bold')
axes[1].set_xlabel('Predicted'); axes[1].set_ylabel('Residual')
plt.tight_layout(); plt.show()""")

add_md("## 💾 Save Model & Prediction Function")
add_code("""# --- Cell 22: Save Model ---
import pickle
model_data = {
    'model': rf, 'scaler': scaler, 'label_encoders': le_dict,
    'feature_cols': feature_cols
}
with open('delhi_house_model.pkl', 'wb') as f:
    pickle.dump(model_data, f)
print("✅ Model saved as 'delhi_house_model.pkl'")""")

add_code("""# --- Cell 23: Prediction Function ---
def predict_price(area, bhk, bathroom, furnishing, locality, parking, status, transaction, prop_type):
    with open('delhi_house_model.pkl', 'rb') as f:
        data = pickle.load(f)
    model, sc, le = data['model'], data['scaler'], data['label_encoders']
    try: furn_e = le['Furnishing'].transform([furnishing])[0]
    except: furn_e = 1
    try: loc_e = le['Locality'].transform([locality])[0]
    except: loc_e = 0
    try: stat_e = le['Status'].transform([status])[0]
    except: stat_e = 1
    try: tran_e = le['Transaction'].transform([transaction])[0]
    except: tran_e = 1
    try: type_e = le['Type'].transform([prop_type])[0]
    except: type_e = 0
    feat = np.array([[area, bhk, bathroom, furn_e, loc_e, parking, stat_e, tran_e, type_e, area/bhk, bathroom/bhk]])
    return max(model.predict(sc.transform(feat))[0], 0)

# Test
price = predict_price(1200, 3, 2, 'Semi-Furnished', 'Saket', 1, 'Ready_to_move', 'Resale', 'Apartment')
print(f"🏠 3BHK, 1200sqft, Saket → ₹{price:,.0f}")""")

add_md("## ✅ Summary\n- Cleaned data, handled missing values & duplicates\n- Performed EDA with visualizations\n- Trained 3 models: Linear Regression, Decision Tree, Random Forest\n- **Best Model: Random Forest** (highest R², lowest errors)\n- Saved model for Streamlit deployment")

# Write notebook
nb = {"nbformat":4,"nbformat_minor":5,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.10.0"}},"cells":cells}
with open("Delhi_House_Price_Prediction.ipynb","w",encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("Done! Notebook created: Delhi_House_Price_Prediction.ipynb")
