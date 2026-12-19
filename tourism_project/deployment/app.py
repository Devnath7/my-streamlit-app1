
# Importing library for file handling
import os

# Importing library for building the Streamlit application
import streamlit as st

# Importing library for data handling
import pandas as pd

# Importing library for loading the trained model
import joblib

# Importing preprocessing components
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Defining the path to the saved tourism prediction model
model_path = os.path.join(
    os.path.dirname(__file__),
    "best_tourism_model_v2.joblib"
)

# Checking if the trained model exists
if not os.path.exists(model_path):
    st.error("Trained model not found. Please run train.py first.")
    st.stop()

# Loading the trained model
model = joblib.load(model_path)

# Displaying the application title and description
st.title("Tourism Package Prediction App")

st.write("""
This application predicts whether a customer is likely
to purchase a tourism package based on their personal,
travel, and contact details.

Enter the customer information below to get a prediction.
""")


# Identifying numerical features used during training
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


# Identifying categorical features used during training
categorical_features = [
    "TypeofContact",
    "Occupation",
    "Gender",
    "ProductPitched",
    "MaritalStatus",
    "Designation"
]


# Extracting the fitted preprocessing steps from the saved model
preprocessor = model.steps[0][1]

numeric_scaler = None
categorical_encoder = None

for name, transformer, columns in preprocessor.transformers_:

    if isinstance(transformer, StandardScaler):
        numeric_scaler = transformer

    if isinstance(transformer, OneHotEncoder):
        categorical_encoder = transformer

# Checking if the required preprocessing components are available
if numeric_scaler is None or categorical_encoder is None:
    st.error("Required preprocessing components were not found.")
    st.stop()


# Creating numerical input fields
input_values = {}

st.subheader("Customer Information")

# Numerical customer inputs
for i, feature in enumerate(numeric_features):

    if feature in ["Passport", "OwnCar"]:

        input_values[feature] = st.selectbox(
            feature,
            [0, 1],
            help="Select 0 for No or 1 for Yes."
        )

    else:

        # Use training mean as initial input value
        default_value = float(numeric_scaler.mean_[i])

        input_values[feature] = st.number_input(
            feature,
            value=round(default_value, 2),
            step=1.0,
            format="%.2f"
        )


st.subheader("Travel and Personal Preferences")

# Categorical customer inputs
for i, feature in enumerate(categorical_features):

    # Use categories learned during model training
    categories = [
        value
        for value in categorical_encoder.categories_[i]
        if not pd.isna(value)
    ]

    input_values[feature] = st.selectbox(
        feature,
        categories
    )


# Create input dataframe
input_data = pd.DataFrame([input_values])

# Maintain the feature order used during training
input_data = input_data[
    numeric_features + categorical_features
]


# Setting the classification threshold to 0.45
classification_threshold = 0.45


# Predicting whether the customer will purchase a tourism package
if st.button("Predict Package Purchase"):

    try:

        # Calculating the probability of purchasing a package
        prediction_proba = model.predict_proba(input_data)[:, 1][0]

        # Applying the classification threshold
        prediction = int(
            prediction_proba >= classification_threshold
        )

        # Displaying the prediction result
        st.subheader("Prediction Result")

        if prediction == 1:

            st.success(
                "The customer is likely to purchase "
                "the tourism package."
            )

        else:

            st.info(
                "The customer is unlikely to purchase "
                "the tourism package."
            )

        # Displaying the predicted purchase probability
        st.write(
            f"Predicted Purchase Probability: "
            f"{prediction_proba:.2%}"
        )

    except Exception as e:

        st.error(f"Prediction failed: {e}")
