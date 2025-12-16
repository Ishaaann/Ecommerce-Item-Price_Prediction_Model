import pandas as pd
import re
import os

dataset_dir = r'D:\Study\ML\Amazon_ML_Challenge\student_resource\dataset'
train_path = os.path.join(dataset_dir, 'train.csv')
test_path = os.path.join(dataset_dir, 'test.csv')

def get_unit(text):
    match = re.search(r'Unit:\s*([A-Za-z]+)', text)
    return match.group(1) if match else None

def get_price(text):
    match = re.search(r'Price:\s*([\d.]+)', text)
    return float(match.group(1)) if match else None

def get_brand(text):
    match = re.search(r'Item Name:\s*([A-Za-z0-9\s]+)', text)
    return match.group(1).strip() if match else None

def has_special_chars(text):
    return int(bool(re.search(r'[^A-Za-z0-9\s]', text)))

def uppercase_ratio(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0
    upper = [c for c in letters if c.isupper()]
    return len(upper) / len(letters)

def isBulk(text):
    lower_text = text.lower()
    return int('bulk' in lower_text or 'pack of' in lower_text or 'wholesale' in lower_text or 'pack' in lower_text)

def extract_features_from_content(ds):
    text = ds["catalog_content"]
    
    ds['value'] = text.apply(get_price).astype(float)
    ds['unit'] = text.apply(get_unit)
    ds['brand'] = text.apply(get_brand)

    #handling binary features
    lower_text = text.str.lower()
    ds['is_gluten_free'] = lower_text.str.contains('gluten-free|gluten free', regex=True).astype(int)
    ds['is_nut_free'] = lower_text.str.contains('nut-free|nut free', regex=True).astype(int)
    ds['word_count'] = text.str.split().str.len()
    ds['num_sentences'] = text.str.count(r'\.') + text.str.count('!') + text.str.count(r'\?')
    
    ds['has_premium'] = lower_text.str.contains('premium|gourmet|luxury|deluxe', regex=True).astype(int)
    ds['has_organic'] = lower_text.str.contains('organic').astype(int)
    ds['has_natural'] = lower_text.str.contains('natural').astype(int)
    ds['has_special_chars'] = text.apply(has_special_chars)
    ds['uppercase_ratio'] = text.apply(uppercase_ratio)
    ds['is_bulk'] = text.apply(isBulk)
    ds['is_bulk'] = ((ds['is_bulk'] == 1) | (ds['value'] > 50)).astype(int)

    return ds

def preprocess_data(train_path, test_path):
    train_data = pd.read_csv(train_path)
    test_data = pd.read_csv(test_path)

    train_features = extract_features_from_content(train_data.copy())
    test_features = extract_features_from_content(test_data.copy())

    train_colns = ['sample_id', 'catalog_content', 'price', 'is_gluten_free', 'is_nut_free','has_organic', 'has_natural', 'word_count',
                   'num_sentences', 'has_premium', 'has_special_chars', 'uppercase_ratio', 'is_bulk', 'value', 'unit', 'brand']
    
    test_colns = ['sample_id', 'catalog_content', 'is_gluten_free', 'is_nut_free','has_organic', 'has_natural', 'word_count',
                   'num_sentences', 'has_premium', 'has_special_chars', 'uppercase_ratio', 'is_bulk', 'value', 'unit', 'brand']

    train_features = train_features[train_colns]
    test_features = test_features[test_colns]

    train_features.to_csv('processed_train.csv', index=False)
    test_features.to_csv('processed_test.csv', index=False)
    print("processing done")
    return train_features, test_features

train_ds, test_ds = preprocess_data(train_path, test_path)
print('end of preproc')