import streamlit as st
import pandas as pd
import numpy as np
import kagglehub
import joblib
import os

@st.cache_resource
def load_data(dataset_name : str):
    path = kagglehub.dataset_download(dataset_name)
    name = os.listdir(path)[0]
    full_path = os.path.join(path, name)
    return pd.read_csv(full_path)

### Create pretty form
@st.cache_resource
def load_model_and_preprocessor(model_name : str, preprocessor_name : str) -> tuple:

    model = joblib.load(model_name)
    preprocessor = joblib.load(preprocessor_name)

    return model, preprocessor

def predict(df : pd.DataFrame, model, preprocessor) -> np.ndarray:

    X = preprocessor.transform(df)
    y_pred = model.predict(X)
    return y_pred

def create_pretty_form(df : pd.DataFrame) -> dict:
    """
    Automatically generates a pretty form in Streamlit based on a pandas DataFrame.

    Args:
        df (pd.DataFrame): The DataFrame used to create the form.

    Returns:
        dict: A dictionary containing user inputs for each field.
    """
    user_inputs = {}

    with st.form("Generated Form"):

        st.write("### Fill in the form fields")

        num_cols = 3
        col1, col2, col3 = st.columns(num_cols)
        cols = [col1, col2, col3]

        for i,column in enumerate(df.columns):

            dtype = df[column].dtype
            unique_values = df[column].unique()
            current_col = cols[i % num_cols]

            with current_col:

                if dtype == 'object':

                    user_inputs[column] = st.selectbox(
                        f"{column} (Choose one):", unique_values
                    )

                elif pd.api.types.is_numeric_dtype(dtype):

                    user_inputs[column] = st.number_input(
                        label=f"{column} (Enter a value):",
                        value=float(df[column].median()),
                    )

                elif pd.api.types.is_bool_dtype(dtype):
                    user_inputs[column] = st.checkbox(f"{column}:")

                else:
                    user_inputs[column] = st.text_input(f"{column} (Enter a value):")

        submitted = st.form_submit_button("Submit")

    return user_inputs, submitted

def main():
    
    dataset_name = "reihanenamdari/breast-cancer"
    model_name = "dt.joblib"
    preprocessor_name = "preporcessor.joblib"

    df = load_data(dataset_name)
    model, preprocessor = load_model_and_preprocessor(model_name, preprocessor_name)

    st.title("Breast Cancel Survival Prediction")
    st.write("Please fill in the following fields to get a prediction.")

    user_inputs,submitted = create_pretty_form(df)

    if submitted:
        data = pd.DataFrame(user_inputs, index=[0])
        predictions = predict(data, model, preprocessor)
        st.success(f"Prediction : {predictions[0]}")

if __name__ == "__main__":
    main()