
# Importing libraries for data handling
import os
import pandas as pd

# Importing libraries for preprocessing and pipelines
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline

# Importing libraries for model training and evaluation
import xgboost as xgb
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report

# Importing library for saving the model
import joblib

# Importing library for experiment tracking
import mlflow


# Setting up MLflow tracking and experiment name
mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("Tourism_Package_Prediction")


# Loading the training and testing files created by prep.py
Xtrain = pd.read_csv("Xtrain.csv")
Xtest = pd.read_csv("Xtest.csv")

ytrain = pd.read_csv("ytrain.csv").squeeze()
ytest = pd.read_csv("ytest.csv").squeeze()

print("Train-test split files loaded successfully.")


# Identifying numerical features
numeric_features = [
    "Age",
    "CityTier",
    "DurationOfPitch",
    "NumberOfPersonVisiting",
    "NumberOfFollowups",
    "PreferredPropertyStar",
    "NumberOfTrips",
    "Passport",
    "PitchSatisfactionScore",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "MonthlyIncome"
]


# Identifying categorical features
categorical_features = [
    "TypeofContact",
    "Occupation",
    "Gender",
    "ProductPitched",
    "MaritalStatus",
    "Designation"
]


# Calculating class weight to handle class imbalance
class_weight = ytrain.value_counts()[0] / ytrain.value_counts()[1]

print(f"Class Weight: {class_weight:.2f}")


# Creating the preprocessing pipeline
preprocessor = make_column_transformer(
    (StandardScaler(), numeric_features),
    (OneHotEncoder(handle_unknown="ignore"), categorical_features)
)


# Defining the XGBoost classification model
xgb_model = xgb.XGBClassifier(
    scale_pos_weight=class_weight,
    random_state=42
)


# Defining a smaller hyperparameter grid for GitHub Actions
param_grid = {
    "xgbclassifier__n_estimators": [50, 100],
    "xgbclassifier__max_depth": [2, 3],
    "xgbclassifier__learning_rate": [0.05, 0.1]
}


# Combining preprocessing and model into a pipeline
model_pipeline = make_pipeline(
    preprocessor,
    xgb_model
)


# Starting the MLflow experiment run
with mlflow.start_run():

    # Performing GridSearchCV with 5-fold cross-validation
    grid_search = GridSearchCV(
        model_pipeline,
        param_grid,
        cv=5,
        scoring="recall",
        n_jobs=-1
    )

    grid_search.fit(Xtrain, ytrain)

    # Getting the results of all parameter combinations
    results = grid_search.cv_results_

    # Logging each parameter combination and its cross-validation scores to MLflow
    
    for i in range(len(results["params"])):

        param_set = results["params"][i]
        mean_score = results["mean_test_score"][i]
        std_score = results["std_test_score"][i]

        with mlflow.start_run(nested=True):

            mlflow.log_params(param_set)

            mlflow.log_metric(
                "mean_test_score",
                mean_score
            )

            mlflow.log_metric(
                "std_test_score",
                std_score
            )

    # Logging the best hyperparameters
    mlflow.log_params(
        grid_search.best_params_
    )

    print("Best Parameters:")
    print(grid_search.best_params_)

    # Selecting the best model
    best_model = grid_search.best_estimator_

    # Setting the classification threshold to 0.45
    classification_threshold = 0.45

   # Predicting results on training data
    y_pred_train_proba = best_model.predict_proba(Xtrain)[:, 1]
    y_pred_train = (
        y_pred_train_proba >= classification_threshold
    ).astype(int)

    # Predicting results on testing data
    y_pred_test_proba = best_model.predict_proba(Xtest)[:, 1]
    y_pred_test = (
        y_pred_test_proba >= classification_threshold
    ).astype(int)

    # Generating classification reports
    train_report = classification_report(
        ytrain,
        y_pred_train,
        output_dict=True
    )
    
    test_report = classification_report(
        ytest,
        y_pred_test,
        output_dict=True
    )

    print("\nClassification Report:")
    print(classification_report(ytest, y_pred_test))

    # Logging training and testing metrics to MLflow
    mlflow.log_metrics({
        "train_accuracy": train_report["accuracy"],
        "train_precision": train_report["1"]["precision"],
        "train_recall": train_report["1"]["recall"],
        "train_f1_score": train_report["1"]["f1-score"],
        "test_accuracy": test_report["accuracy"],
        "test_precision": test_report["1"]["precision"],
        "test_recall": test_report["1"]["recall"],
        "test_f1_score": test_report["1"]["f1-score"]
    })

    # Creating the deployment folder and saving the best model
    os.makedirs(
        "tourism_project/deployment",
        exist_ok=True
    )

    model_path = (
        "tourism_project/deployment/"
        "best_tourism_model_v2.joblib"
    )

    joblib.dump(
        best_model,
        model_path
    )

    # Logging the saved model as an MLflow artifact
    mlflow.log_artifact(
        model_path,
        artifact_path="model"
    )

    print(f"\nModel saved to {model_path}")

print("Model training completed successfully.")
