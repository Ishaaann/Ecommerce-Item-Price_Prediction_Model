#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import os
import kagglehub
import matplotlib.pyplot as plt
import seaborn as sns

# In[2]:


DATASET_FOLDER = '/kaggle/input/amazon-ml-challenge-2025-dataset'
train = pd.read_csv(os.path.join(DATASET_FOLDER, 'train.csv'))
test = pd.read_csv(os.path.join(DATASET_FOLDER, 'test.csv'))

# In[3]:


path = kagglehub.model_download("qwen-lm/qwen-3-vl/transformers/235b-a22b-instruct")

print("Path to model files:", path)

# # Performing EDA
# 

# In[4]:


print(train.head())
print(train.info())


# In[5]:


print(train.describe())

# In[6]:


missing = train.isnull().sum().sort_values(ascending = False)
print(missing)

# In[7]:




sns.countplot(x='price', data=train)
plt.title('Class Distribution')
plt.show()

class_counts = train['price'].value_counts()
print("Class Distribution:\n", class_counts)

# In[8]:



labels = train['price']
sns.histplot(train['price'],bins = 50, kde = True)
plt.tight_layout()
plt.show()


# In[9]:


# Plot the distribution of price
plt.figure(figsize=(14, 5))
plt.subplot(1, 2, 1)
sns.histplot(train['price'], bins=50, kde=True)
plt.title('Distribution of Product Price')
plt.xlabel('Price')
plt.ylabel('Frequency')

# The price distribution is likely skewed, so we apply a log transform.
# Using log1p is safer as it correctly handles prices of 0 (log(1+0) = 0).
train['log_price'] = np.log1p(train['price'])

plt.subplot(1, 2, 2)
sns.histplot(train['log_price'], bins=50, kde=True, color='green')
plt.title('Distribution of Log-Transformed Price')
plt.xlabel('Log(1 + Price)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()

print("The raw 'price' distribution is heavily right-skewed.")
print("The log-transformed 'price' is much closer to a normal distribution, making it a better target for training most models.")


# In[10]:


import pandas as pd
import re

def extract_features_from_content(text):
    """
    Extracts structured features from the catalog_content string.
    """
    text = str(text)
    features = {}

    # 1. Extract Value and Unit, then normalize
    value_match = re.search(r"Value:\s*([\d.]+)", text, re.IGNORECASE)
    unit_match = re.search(r"Unit:\s*(\w+)", text, re.IGNORECASE)
    
    value = float(value_match.group(1)) if value_match else None
    unit = unit_match.group(1).lower() if unit_match else 'unknown'

    features['value'] = value
    features['unit'] = unit

    # --- Unit Normalization to Ounces ---
    # You can expand this dictionary with more units as you find them
    unit_to_oz = {
        'ounce': 1.0,
        'oz': 1.0,
        'fl oz': 1.0,        # Fluid oz is a volume, but we'll treat it as 1 for simplicity here
        'pound': 16.0,
        'lb': 16.0,
        'gram': 0.035274,
        'g': 0.035274,
        'count': 0.0        # 'Count' has no weight, so we can set it to 0 or handle separately
    }
    
    # Calculate a normalized quantity. If value or unit is missing, this will be None.
    if value is not None:
        features['normalized_quantity_oz'] = value * unit_to_oz.get(unit, 0.0)
    else:
        features['normalized_quantity_oz'] = None
    
    # 2. Extract Brand from Item Name
    brand_match = re.search(r"Item Name:\s*(\w+)", text, re.IGNORECASE)
    features['brand'] = brand_match.group(1) if brand_match else 'Unknown'

    # 3. Extract Binary Attributes (Keywords)
    lower_text = text.lower()
    features['is_gluten_free'] = 1 if 'gluten-free' in lower_text else 0
    features['is_nut_free'] = 1 if 'nut-free' in lower_text else 0
    features['is_made_in_usa'] = 1 if 'made in usa' in lower_text else 0

    return features

# --- Apply this function to your DataFrame ---

# Assume 'train' is your DataFrame
# 1. Apply the function to the 'catalog_content' column
extracted_data = train['catalog_content'].apply(extract_features_from_content)

# 2. Convert the list of dictionaries into a new DataFrame
features_df = pd.json_normalize(extracted_data)

# 3. Join the new features back to the original DataFrame
train = train.join(features_df)

# Handle any missing values that resulted from the extraction
train['normalized_quantity_oz'].fillna(0, inplace=True) 

print("New features extracted successfully:")
print(train[['price', 'value', 'unit', 'normalized_quantity_oz', 'brand', 'is_gluten_free']].head())

# In[11]:


import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix

# --- Assumption ---
# This code assumes you have already run the feature extraction part.
# The 'train' DataFrame should have the following columns created:
# 'log_price', 'value', 'unit', 'normalized_quantity_oz', 'brand', 'is_gluten_free', etc.

# --- Correctly handle missing values (the safe way) ---
# train['normalized_quantity_oz'] = train['normalized_quantity_oz'].fillna(0) # Example

# For demonstration, let's ensure the required columns exist
if 'log_price' not in train.columns:
    train['log_price'] = np.log1p(train['price'])
if 'normalized_quantity_oz' not in train.columns:
    # This is a placeholder for the feature extraction logic
    train['normalized_quantity_oz'] = pd.to_numeric(train.get('value', 0)).fillna(0)
    train['is_gluten_free'] = train['catalog_content'].str.contains('gluten-free', case=False).astype(int)


# --- 1. Create TF-IDF Features from Unstructured Text ---
print("--- 1. Creating TF-IDF Features ---")

# Initialize the vectorizer. We'll limit it to the top 5000 words.
tfidf = TfidfVectorizer(stop_words='english', max_features=5000)

# Create the sparse matrix of TF-IDF features
X_text = tfidf.fit_transform(train['catalog_content'])

print(f"Shape of TF-IDF features: {X_text.shape}")


# --- 2. Combine All Features into a Single Matrix ---
print("\n--- 2. Combining All Features ---")

# List the names of your new numerical feature columns
# Add any other binary/numerical columns you created here
numerical_feature_cols = [
    'normalized_quantity_oz',
    'is_gluten_free',
    # 'is_nut_free',  # Add this back if you created it
    # 'is_made_in_usa' # Add this back if you created it
]

# Get the dense matrix of your new features
X_numerical = train[numerical_feature_cols].values

# Combine the sparse TF-IDF matrix with your dense numerical features
# We convert the dense matrix to a sparse format (csr_matrix) before stacking
X_combined = hstack([X_text, csr_matrix(X_numerical)])

# Define the target variable
y = train['log_price']

print(f"Shape of the final combined feature matrix (X_combined): {X_combined.shape}")
print("This matrix is now ready for model training.")


# --- 3. Build a Correlation Matrix to Check Relevance ---
print("\n--- 3. Building Correlation Matrix ---")

# For the correlation matrix, we only want to analyze the new, interpretable
# numerical features against the price. Including all 5000 TF-IDF features
# would not be readable or useful.

# Select the relevant columns for the heatmap
correlation_df = train[numerical_feature_cols + ['price', 'log_price']]

# Calculate the correlation matrix
correlation_matrix = correlation_df.corr()

# Plot the heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(
    correlation_matrix,
    annot=True,          # Show the correlation values on the map
    cmap='coolwarm',     # Use a clear color scheme
    fmt=".2f",           # Format numbers to two decimal places
    linewidths=.5
)
plt.title('Correlation Matrix of Engineered Features vs. Price')
plt.show()

# In[12]:


from sklearn.model_selection import train_test_split

# X_combined is your feature matrix and y is your log_price target
X_train, X_val, y_train, y_val = train_test_split(
    X_combined, 
    y, 
    test_size=0.2, # Use 20% of the data for validation
    random_state=42 # for reproducible results
)

print(f"Training set shape: {X_train.shape}")
print(f"Validation set shape: {X_val.shape}")

# In[13]:


import lightgbm as lgb

# Initialize the LightGBM Regressor model
# These are some good starting parameters
lgbm = lgb.LGBMRegressor(
    objective='regression_l1', # L1 loss is Mean Absolute Error, good for price prediction
    metric='mae',
    n_estimators=1000,         # Number of trees
    learning_rate=0.05,
    num_leaves=31,
    random_state=42,
    n_jobs=-1                  # Use all available CPU cores
)

print("--- Training the LightGBM model ---")

# Train the model
lgbm.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],           # Provide the validation set for monitoring
    eval_metric='mae',
    callbacks=[lgb.early_stopping(100)] # Stop if validation score doesn't improve for 100 rounds
)

print("--- Model training complete ---")

# In[14]:


import numpy as np

# Define the SMAPE evaluation function
def smape(y_true, y_pred):
    numerator = np.abs(y_pred - y_true)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    return np.mean(numerator / denominator) * 100

# 1. Make predictions on the validation set
log_preds = lgbm.predict(X_val)

# 2. Convert predictions and true labels back to original price scale
#    Use np.expm1 to reverse the np.log1p transformation
actual_prices = np.expm1(y_val)
predicted_prices = np.expm1(log_preds)

# 3. Ensure no negative predictions (a common edge case)
predicted_prices[predicted_prices < 0] = 0

# 4. Calculate the final SMAPE score
smape_score = smape(actual_prices, predicted_prices)

print(f"\nValidation SMAPE Score: {smape_score:.4f}%")

# In[24]:


import pandas as pd
import numpy as np
from scipy.sparse import hstack, csr_matrix

# --- 0. Load Prerequisites ---
# Ensure your trained model (lgbm), fitted vectorizer (tfidf), 
# and the original full training DataFrame (train) are loaded and ready.

print("--- 1. Loading and Processing Test Data ---")
test = pd.read_csv('/kaggle/input/amazon-ml-challenge-2025-dataset/test.csv')

# --- 2. Apply the Same Feature Engineering ---
# FIXED: Use pd.json_normalize instead of pd.concat
extracted_data_test = test['catalog_content'].apply(extract_features_from_content)
features_df_test = pd.json_normalize(extracted_data_test)

# Join the features back to the test dataframe
test = test.join(features_df_test)

# Handle missing numerical values
test['normalized_quantity_oz'].fillna(0, inplace=True)

# Handle the 'brand' feature robustly
if 'brand' not in train.columns or train['brand'].dtype.name != 'category':
    train['brand'] = train['brand'].astype('category')

if 'brand' in test.columns:
    test['brand_code'] = pd.Categorical(
        test['brand'], categories=train['brand'].cat.categories
    ).codes
else:
    test['brand_code'] = -1

# --- 3. Transform Text and Combine All Features ---
print("--- 3. Transforming and Combining Features for the Test Set ---")
X_text_test = tfidf.transform(test['catalog_content'])

# Use the SAME numerical features you used during training
# This should match what you used when creating X_combined for training
numerical_feature_cols = [
    'normalized_quantity_oz',
    'is_gluten_free',
    # Add any other features you used during training
]

# Filter to only include columns that exist in test
final_numerical_cols = [col for col in numerical_feature_cols if col in test.columns]

print(f"Number of numerical features being used: {len(final_numerical_cols)}")
print(f"Features: {final_numerical_cols}")

# Fill any missing values in these columns
for col in final_numerical_cols:
    if col in test.columns:
        test[col].fillna(0, inplace=True)

X_numerical_test = test[final_numerical_cols].values

print(f"Shape of X_text_test: {X_text_test.shape}")
print(f"Shape of X_numerical_test: {X_numerical_test.shape}")

# Combine into the final feature matrix for the test set
X_test_combined = hstack([X_text_test, csr_matrix(X_numerical_test)])

print(f"Shape of final test features: {X_test_combined.shape}")

# --- 4. Make Predictions ---
print("--- 4. Making Final Predictions ---")
log_price_predictions = lgbm.predict(X_test_combined)
final_predictions = np.expm1(log_price_predictions)
final_predictions[final_predictions < 0] = 0

# --- 5. Create the Submission File ---
print("--- 5. Creating the Submission File ---")
submission_df = pd.DataFrame({
    'sample_id': test['sample_id'],
    'price': final_predictions
})

submission_df.to_csv('output.csv', index=False)
print("\nSubmission file 'output.csv' created successfully!")
print("Here's a preview of your submission file:")
print(submission_df.head())
