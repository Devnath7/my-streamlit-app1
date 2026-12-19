
import pandas as pd
import os

from sklearn.model_selection import train_test_split

DATA_PATH = "tourism_project/data/tourism.csv"

# # Checking if the dataset exists
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

# Loading the tourism dataset
df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully.")

# Removing unnecessary columns
df = df.drop(
    columns=["Unnamed: 0", "CustomerID"],
    errors="ignore"
)

# Correcting inconsistent categorical values
df["Gender"] = df["Gender"].replace({
    "Fe Male": "Female"
})

df["MaritalStatus"] = df["MaritalStatus"].replace({
    "Unmarried": "Single"
})

# Defining the target column
target = "ProdTaken"

# Separating features and target variable
X = df.drop(columns=[target])
y = df[target]

# Splitting the data into training and testing sets
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Saving the training and testing datasets
Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Data prepared: train/test splits written.")
