# a linear regression model to predict spiecies in the iris dataset


# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import os

# Load the iris dataset
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
column_names = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']
df = pd.read_csv(url, names=column_names)

# show the first 5 rows of the dataset
print(df.head())

# Convert species to numerical values
df['species'] = df['species'].astype('category').cat.codes

# show the unique values in the species column
print(f"Unique species in the dataset: {df['species'].unique()}")
print(f"Total species in the dataset: {df['species'].nunique()}")

print("Dataset information:")
print(df.info())


# Split the dataset into features and target variable
X = df.drop('species', axis=1)
y = df['species']

print(f"Number of samples in the dataset: {len(df)}")
print(f"Number of features in the dataset: {len(X.columns)}")
# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create a linear regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error: {mse}")
print(f"R-squared: {r2}")
print(f"Number of samples in the test set: {len(y_test)}")

# plot the AUC curve
fpr, tpr, thresholds = roc_curve(y_test, y_pred, pos_label=2)  # assuming species 2 is the positive class
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")

# save the AUC curve to a png file, in data_out folder
# create the data_out folder if it doesn't exist
if not os.path.exists('data_out'):
    os.makedirs('data_out') 
plt.savefig('data_out/roc_curve.png')
#plt.show()


# save the dataset to a csv file, in data_in folder
# create the data_in folder if it doesn't exist
import os
if not os.path.exists('data_in'):
    os.makedirs('data_in')

df.to_csv('data_in/iris_dataset.csv', index=False)


