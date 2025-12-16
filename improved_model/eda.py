import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

dataset_dir = 'D:\Study\ML\Amazon_ML_Challenge\student_resource\dataset'
train_path = os.path.join(dataset_dir, 'train.csv')
test_path = os.path.join(dataset_dir, 'test.csv')

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# def plot_target_distribution(df, target_col):
#     plt.figure(figsize = (8,6))
#     sns.countplot(x = "price", data = train_df)
#     plt.title('Target Variable Distribution')
#     plt.show()

# if __name__ == "__main__":
#     plot_target_distribution(train_df, 'price')


sns.countplot(x='price', data=train_df)
plt.title('Class Distribution')
plt.show()

class_counts = train_df['price'].value_counts()
print("Class Distribution:\n", class_counts)
    