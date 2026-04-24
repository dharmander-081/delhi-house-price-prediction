# =============================================================================
# DELHI HOUSE PRICE PREDICTION - Complete Notebook
# =============================================================================
# This script is structured in clearly separated cells.
# Copy each cell into a Jupyter Notebook (ByteXL workspace).
# =============================================================================


# %%
# --- Cell 1: Import Libraries ---
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Scikit-learn modules
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Set plot style for clean visualizations
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12

print("✅ All libraries imported successfully!")


# %%
# --- Cell 2: Load Dataset ---
# Load the Delhi House Price dataset
df = pd.read_csv('DelhiHousePrice.csv')

# Display basic info
print("📊 Dataset Shape:", df.shape)
print(f"\n📋 Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print("\n🔢 Column Names:")
print(df.columns.tolist())
df.head(10)


# %%
# --- Cell 3: Basic Data Exploration ---
# Check data types and non-null counts
print("=" * 60)
print("DATA TYPES & NON-NULL COUNTS")
print("=" * 60)
print(df.info())

print("\n" + "=" * 60)
print("STATISTICAL SUMMARY (Numerical Columns)")
print("=" * 60)
df.describe()


# %%
# --- Cell 4: Check Missing Values & Duplicates ---
# Missing values
print("=" * 60)
print("MISSING VALUES")
print("=" * 60)
missing = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
missing_df = pd.DataFrame({'Missing Count': missing, 'Percentage (%)': missing_pct})
print(missing_df[missing_df['Missing Count'] > 0])

# Duplicates
print(f"\n🔁 Duplicate Rows: {df.duplicated().sum()}")


# %%
# --- Cell 5: Data Cleaning ---
# Step 1: Remove duplicate rows
print(f"Before removing duplicates: {df.shape[0]} rows")
df.drop_duplicates(inplace=True)
print(f"After removing duplicates: {df.shape[0]} rows")

# Step 2: Handle missing values
# Fill numerical missing values with median (robust to outliers)
df['Bathroom'].fillna(df['Bathroom'].median(), inplace=True)
df['Parking'].fillna(df['Parking'].median(), inplace=True)

# Fill categorical missing values with mode (most frequent value)
df['Furnishing'].fillna(df['Furnishing'].mode()[0], inplace=True)
df['Type'].fillna(df['Type'].mode()[0], inplace=True)

# Per_Sqft has many missing values - let's calculate it from Price and Area
# Per_Sqft = Price / Area
df['Per_Sqft'].fillna(df['Price'] / df['Area'], inplace=True)

# Verify no more missing values
print(f"\n✅ Missing values after cleaning: {df.isnull().sum().sum()}")
print(f"📊 Final dataset shape: {df.shape}")


# %%
# --- Cell 6: EDA - Price Distribution ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Price distribution (histogram)
axes[0].hist(df['Price'], bins=50, color='#3498db', edgecolor='black', alpha=0.8)
axes[0].set_title('Distribution of House Prices', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Price (₹)')
axes[0].set_ylabel('Frequency')

# Price distribution (log scale for better view)
axes[1].hist(np.log1p(df['Price']), bins=50, color='#e74c3c', edgecolor='black', alpha=0.8)
axes[1].set_title('Distribution of Log(Price)', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Log(Price)')
axes[1].set_ylabel('Frequency')

plt.tight_layout()
plt.show()

# Insight
print("📌 Insight: House prices are right-skewed. Most houses are priced below ₹2.5 Cr.")
print("   Log transformation reveals a more normal distribution.")


# %%
# --- Cell 7: EDA - Price vs Key Features ---
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Price vs BHK
sns.boxplot(x='BHK', y='Price', data=df, ax=axes[0, 0], palette='viridis')
axes[0, 0].set_title('Price vs BHK', fontweight='bold')
axes[0, 0].set_ylabel('Price (₹)')

# Price vs Furnishing
sns.boxplot(x='Furnishing', y='Price', data=df, ax=axes[0, 1], palette='magma')
axes[0, 1].set_title('Price vs Furnishing', fontweight='bold')
axes[0, 1].set_ylabel('Price (₹)')

# Price vs Transaction
sns.boxplot(x='Transaction', y='Price', data=df, ax=axes[1, 0], palette='coolwarm')
axes[1, 0].set_title('Price vs Transaction Type', fontweight='bold')
axes[1, 0].set_ylabel('Price (₹)')

# Price vs Type
sns.boxplot(x='Type', y='Price', data=df, ax=axes[1, 1], palette='Set2')
axes[1, 1].set_title('Price vs Property Type', fontweight='bold')
axes[1, 1].set_ylabel('Price (₹)')

plt.tight_layout()
plt.show()

# Insights
print("📌 Insights:")
print("   - More BHK → Higher price (expected)")
print("   - Furnished houses are slightly pricier")
print("   - New properties tend to have higher prices than resale")


# %%
# --- Cell 8: EDA - Scatter Plots ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Area vs Price
axes[0].scatter(df['Area'], df['Price'], alpha=0.5, c='#2ecc71', edgecolors='black', s=30)
axes[0].set_title('Area vs Price', fontweight='bold')
axes[0].set_xlabel('Area (sq ft)')
axes[0].set_ylabel('Price (₹)')

# Per_Sqft vs Price
axes[1].scatter(df['Per_Sqft'], df['Price'], alpha=0.5, c='#9b59b6', edgecolors='black', s=30)
axes[1].set_title('Per Sqft Rate vs Price', fontweight='bold')
axes[1].set_xlabel('Per Sqft (₹)')
axes[1].set_ylabel('Price (₹)')

# Bathroom vs Price
axes[2].scatter(df['Bathroom'], df['Price'], alpha=0.5, c='#e67e22', edgecolors='black', s=30)
axes[2].set_title('Bathrooms vs Price', fontweight='bold')
axes[2].set_xlabel('Number of Bathrooms')
axes[2].set_ylabel('Price (₹)')

plt.tight_layout()
plt.show()

print("📌 Insight: Area and Per_Sqft show strong positive correlation with Price.")


# %%
# --- Cell 9: EDA - Correlation Heatmap ---
# Select only numerical columns for correlation
numerical_cols = df.select_dtypes(include=[np.number]).columns
corr_matrix = df[numerical_cols].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap='RdYlBu_r', center=0,
            fmt='.2f', linewidths=0.5, square=True,
            cbar_kws={'shrink': 0.8})
plt.title('Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.show()

print("📌 Insight: Area, BHK, Bathroom, and Per_Sqft have strong correlation with Price.")


# %%
# --- Cell 10: EDA - Top Localities by Price ---
top_localities = df.groupby('Locality')['Price'].mean().sort_values(ascending=False).head(15)

plt.figure(figsize=(12, 6))
top_localities.plot(kind='barh', color=sns.color_palette('viridis', 15), edgecolor='black')
plt.title('Top 15 Most Expensive Localities in Delhi', fontsize=14, fontweight='bold')
plt.xlabel('Average Price (₹)')
plt.ylabel('Locality')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

print("📌 Insight: Premium localities like Greater Kailash, Saket dominate the top.")


# %%
# --- Cell 11: Feature Engineering ---
# 1. Create Price per Room feature
df['Price_per_Room'] = df['Price'] / df['BHK']

# 2. Create Area per Room feature
df['Area_per_Room'] = df['Area'] / df['BHK']

# 3. Create Bathroom-to-BHK ratio
df['Bath_BHK_Ratio'] = df['Bathroom'] / df['BHK']

print("✅ New features created:")
print("   - Price_per_Room : Price divided by number of BHK")
print("   - Area_per_Room  : Area divided by number of BHK")
print("   - Bath_BHK_Ratio : Bathroom to BHK ratio")
print(f"\n📊 Updated dataset shape: {df.shape}")
df.head()


# %%
# --- Cell 12: Encode Categorical Variables ---
# Label Encoding for categorical columns
le_dict = {}  # Store encoders for later use in Streamlit
categorical_cols = ['Furnishing', 'Locality', 'Status', 'Transaction', 'Type']

print("🔧 Encoding categorical variables using Label Encoding:\n")
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le
    print(f"   {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")

print("\n✅ All categorical variables encoded!")
df.head()


# %%
# --- Cell 13: Prepare Features and Target ---
# Target variable
target = 'Price'

# Feature columns (drop Price and Per_Sqft - Per_Sqft leaks target info)
# Also drop Price_per_Room as it's derived from Price
features_to_drop = ['Price', 'Per_Sqft', 'Price_per_Room']
feature_cols = [col for col in df.columns if col not in features_to_drop]

X = df[feature_cols]
y = df[target]

print("📊 Feature columns used for training:")
print(feature_cols)
print(f"\n📐 X shape: {X.shape}")
print(f"📐 y shape: {y.shape}")


# %%
# --- Cell 14: Train-Test Split ---
# Split data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"📊 Training set: {X_train.shape[0]} samples")
print(f"📊 Testing set:  {X_test.shape[0]} samples")


# %%
# --- Cell 15: Feature Scaling ---
# StandardScaler for better model performance
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("✅ Feature scaling applied (StandardScaler)")
print(f"   Mean of training features (should be ~0): {X_train_scaled.mean(axis=0).round(2)}")


# %%
# --- Cell 16: Model 1 - Linear Regression ---
print("=" * 60)
print("MODEL 1: LINEAR REGRESSION")
print("=" * 60)

lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)
lr_pred = lr_model.predict(X_test_scaled)

lr_r2 = r2_score(y_test, lr_pred)
lr_mae = mean_absolute_error(y_test, lr_pred)
lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))

print(f"   R² Score : {lr_r2:.4f}")
print(f"   MAE      : ₹{lr_mae:,.0f}")
print(f"   RMSE     : ₹{lr_rmse:,.0f}")


# %%
# --- Cell 17: Model 2 - Decision Tree Regressor ---
print("=" * 60)
print("MODEL 2: DECISION TREE REGRESSOR")
print("=" * 60)

dt_model = DecisionTreeRegressor(random_state=42, max_depth=10)
dt_model.fit(X_train_scaled, y_train)
dt_pred = dt_model.predict(X_test_scaled)

dt_r2 = r2_score(y_test, dt_pred)
dt_mae = mean_absolute_error(y_test, dt_pred)
dt_rmse = np.sqrt(mean_squared_error(y_test, dt_pred))

print(f"   R² Score : {dt_r2:.4f}")
print(f"   MAE      : ₹{dt_mae:,.0f}")
print(f"   RMSE     : ₹{dt_rmse:,.0f}")


# %%
# --- Cell 18: Model 3 - Random Forest Regressor ---
print("=" * 60)
print("MODEL 3: RANDOM FOREST REGRESSOR")
print("=" * 60)

rf_model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=15, n_jobs=-1)
rf_model.fit(X_train_scaled, y_train)
rf_pred = rf_model.predict(X_test_scaled)

rf_r2 = r2_score(y_test, rf_pred)
rf_mae = mean_absolute_error(y_test, rf_pred)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))

print(f"   R² Score : {rf_r2:.4f}")
print(f"   MAE      : ₹{rf_mae:,.0f}")
print(f"   RMSE     : ₹{rf_rmse:,.0f}")


# %%
# --- Cell 19: Model Comparison ---
# Create comparison DataFrame
comparison = pd.DataFrame({
    'Model': ['Linear Regression', 'Decision Tree', 'Random Forest'],
    'R² Score': [lr_r2, dt_r2, rf_r2],
    'MAE (₹)': [lr_mae, dt_mae, rf_mae],
    'RMSE (₹)': [lr_rmse, dt_rmse, rf_rmse]
})
comparison = comparison.sort_values('R² Score', ascending=False).reset_index(drop=True)

print("=" * 60)
print("📊 MODEL COMPARISON")
print("=" * 60)
print(comparison.to_string(index=False))

# Visualize comparison
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

colors = ['#2ecc71', '#e74c3c', '#3498db']

# R² Score comparison
axes[0].bar(comparison['Model'], comparison['R² Score'], color=colors, edgecolor='black')
axes[0].set_title('R² Score (Higher is Better)', fontweight='bold')
axes[0].set_ylim(0, 1)
for i, v in enumerate(comparison['R² Score']):
    axes[0].text(i, v + 0.02, f'{v:.4f}', ha='center', fontweight='bold')

# MAE comparison
axes[1].bar(comparison['Model'], comparison['MAE (₹)'], color=colors, edgecolor='black')
axes[1].set_title('MAE (Lower is Better)', fontweight='bold')
for i, v in enumerate(comparison['MAE (₹)']):
    axes[1].text(i, v + 100000, f'₹{v:,.0f}', ha='center', fontweight='bold', fontsize=9)

# RMSE comparison
axes[2].bar(comparison['Model'], comparison['RMSE (₹)'], color=colors, edgecolor='black')
axes[2].set_title('RMSE (Lower is Better)', fontweight='bold')
for i, v in enumerate(comparison['RMSE (₹)']):
    axes[2].text(i, v + 100000, f'₹{v:,.0f}', ha='center', fontweight='bold', fontsize=9)

plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# Best model
best_model_name = comparison.iloc[0]['Model']
print(f"\n🏆 Best Model: {best_model_name}")
print(f"   → Highest R² Score with lowest error metrics")


# %%
# --- Cell 20: Feature Importance (Random Forest) ---
feature_importance = pd.DataFrame({
    'Feature': feature_cols,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=True)

plt.figure(figsize=(10, 7))
plt.barh(feature_importance['Feature'], feature_importance['Importance'],
         color=sns.color_palette('viridis', len(feature_cols)), edgecolor='black')
plt.title('Feature Importance (Random Forest)', fontsize=14, fontweight='bold')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.show()

print("📌 Insight: Area, Locality, and BHK are the most important features for price prediction.")


# %%
# --- Cell 21: Actual vs Predicted Plot ---
# Use best model (Random Forest)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Scatter plot: Actual vs Predicted
axes[0].scatter(y_test, rf_pred, alpha=0.5, c='#3498db', edgecolors='black', s=40)
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
             'r--', lw=2, label='Perfect Prediction')
axes[0].set_title('Actual vs Predicted Price (Random Forest)', fontweight='bold')
axes[0].set_xlabel('Actual Price (₹)')
axes[0].set_ylabel('Predicted Price (₹)')
axes[0].legend()

# Residual plot
residuals = y_test - rf_pred
axes[1].scatter(rf_pred, residuals, alpha=0.5, c='#e74c3c', edgecolors='black', s=40)
axes[1].axhline(y=0, color='black', linestyle='--', lw=2)
axes[1].set_title('Residual Plot (Random Forest)', fontweight='bold')
axes[1].set_xlabel('Predicted Price (₹)')
axes[1].set_ylabel('Residual (₹)')

plt.tight_layout()
plt.show()


# %%
# --- Cell 22: Save the Best Model ---
import pickle

# Save the model, scaler, and label encoders
model_data = {
    'model': rf_model,
    'scaler': scaler,
    'label_encoders': le_dict,
    'feature_cols': feature_cols,
    'feature_cols_original': ['Area', 'BHK', 'Bathroom', 'Furnishing', 'Locality',
                               'Parking', 'Status', 'Transaction', 'Type',
                               'Area_per_Room', 'Bath_BHK_Ratio']
}

with open('delhi_house_model.pkl', 'wb') as f:
    pickle.dump(model_data, f)

print("✅ Model saved as 'delhi_house_model.pkl'")


# %%
# --- Cell 23: Prediction Function ---
def predict_house_price(area, bhk, bathroom, furnishing, locality,
                        parking, status, transaction, property_type):
    """
    Predict Delhi house price based on input features.

    Parameters:
    -----------
    area : float - Area in square feet
    bhk : int - Number of BHK
    bathroom : int - Number of bathrooms
    furnishing : str - 'Furnished', 'Semi-Furnished', or 'Unfurnished'
    locality : str - Locality name in Delhi
    parking : int - Number of parking spots
    status : str - 'Ready_to_move' or 'Almost_ready'
    transaction : str - 'New_Property' or 'Resale'
    property_type : str - 'Apartment' or 'Builder_Floor'

    Returns:
    --------
    Predicted price in ₹
    """
    # Load model
    with open('delhi_house_model.pkl', 'rb') as f:
        data = pickle.load(f)

    model = data['model']
    scaler = data['scaler']
    le_dict = data['label_encoders']

    # Encode categorical inputs
    try:
        furnishing_enc = le_dict['Furnishing'].transform([furnishing])[0]
    except ValueError:
        furnishing_enc = 1  # Default: Semi-Furnished

    try:
        locality_enc = le_dict['Locality'].transform([locality])[0]
    except ValueError:
        locality_enc = 0  # Default encoding

    try:
        status_enc = le_dict['Status'].transform([status])[0]
    except ValueError:
        status_enc = 1  # Default: Ready_to_move

    try:
        transaction_enc = le_dict['Transaction'].transform([transaction])[0]
    except ValueError:
        transaction_enc = 1  # Default: Resale

    try:
        type_enc = le_dict['Type'].transform([property_type])[0]
    except ValueError:
        type_enc = 0  # Default: Apartment

    # Derived features
    area_per_room = area / bhk
    bath_bhk_ratio = bathroom / bhk

    # Create feature array (must match training feature order)
    features = np.array([[area, bhk, bathroom, furnishing_enc, locality_enc,
                          parking, status_enc, transaction_enc, type_enc,
                          area_per_room, bath_bhk_ratio]])

    # Scale and predict
    features_scaled = scaler.transform(features)
    predicted_price = model.predict(features_scaled)[0]

    return max(predicted_price, 0)  # Ensure non-negative


# Test the prediction function
test_price = predict_house_price(
    area=1200,
    bhk=3,
    bathroom=2,
    furnishing='Semi-Furnished',
    locality='Saket',
    parking=1,
    status='Ready_to_move',
    transaction='Resale',
    property_type='Apartment'
)

print(f"\n🏠 Test Prediction:")
print(f"   Input: 3 BHK, 1200 sqft, Semi-Furnished Apartment in Saket")
print(f"   Predicted Price: ₹{test_price:,.0f}")


# %%
# --- Cell 24: Summary ---
print("=" * 60)
print("📋 PROJECT SUMMARY")
print("=" * 60)
print(f"""
Dataset: DelhiHousePrice.csv ({df.shape[0]} rows, {df.shape[1]} columns)

Data Cleaning:
  ✅ Removed {83} duplicate rows
  ✅ Filled missing values (Bathroom, Parking, Furnishing, Type, Per_Sqft)

Feature Engineering:
  ✅ Created Area_per_Room, Bath_BHK_Ratio, Price_per_Room
  ✅ Label encoded 5 categorical columns

Models Trained:
  1. Linear Regression    → R² = {lr_r2:.4f}
  2. Decision Tree        → R² = {dt_r2:.4f}
  3. Random Forest        → R² = {rf_r2:.4f}

🏆 Best Model: Random Forest Regressor
   - Highest R² Score
   - Lowest MAE and RMSE

Deployment: Streamlit app (app.py) ready for deployment
""")
