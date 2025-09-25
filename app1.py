import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objs as go
import numpy as np
import joblib
import torch
import json
import os

# ---------------------------
# Base directory (update if needed)
# ---------------------------
BASE_DIR = "C:/D drive files/2008-2023"

# ---------------------------
# Page configuration
# ---------------------------
st.set_page_config(
    page_title="IPL Analytics & Prediction Dashboard",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------
# Data Loading Functions
# ---------------------------
@st.cache_data
def load_analysis_data():
    try:
        deliveries_data = pd.read_excel(os.path.join(BASE_DIR, 'analysis_ball_by_ball_2008_2023.xlsx'))
        match_data = pd.read_excel(os.path.join(BASE_DIR, 'analysis_ipl_match_result_2008_2023.xlsx'))
        return deliveries_data, match_data
    except FileNotFoundError:
        st.error("Analysis Excel files not found. Ensure they are in: " + BASE_DIR)
        return None, None

@st.cache_resource
def load_score_prediction_model():
    try:
        model_path = os.path.join(BASE_DIR, 'forest_model.pkl')
        regressor = joblib.load(model_path)
        return regressor
    except FileNotFoundError:
        st.error("Score prediction model not found at: " + model_path)
        return None

@st.cache_resource
def load_powerplay_model():
    try:
        encode_path = os.path.join(BASE_DIR, 'Powerplay Score', 'dataset', 'label_encode.json')
        model_path = os.path.join(BASE_DIR, 'Powerplay Score', 'model', 'v2_test15_model.pt')

        with open(encode_path) as f:
            encode_data = json.load(f)

        class LinearRegression(torch.nn.Module):
            def __init__(self, inputSize, outputSize):
                super(LinearRegression, self).__init__()
                self.linear = torch.nn.Linear(inputSize, outputSize)

            def forward(self, x):
                return self.linear(x)

        loaded_model = LinearRegression(20, 1)
        loaded_model.load_state_dict(torch.load(model_path)['model_state_dict'])
        loaded_model.eval()
        return loaded_model, encode_data
    except FileNotFoundError as e:
        st.error(f"Powerplay model or encoding JSON not found: {e}")
        return None, None

@st.cache_resource
def load_winner_prediction_model():
    try:
        model_path = os.path.join(BASE_DIR, 'Winner prediction', 'model.pkl')
        historic_path = os.path.join(BASE_DIR, 'Winner prediction', 'matches.xlsx')
        model = joblib.load(model_path)
        historic_data = pd.read_excel(historic_path)
        return model, historic_data
    except FileNotFoundError:
        st.error("Winner prediction files not found in 'Winner prediction/' folder")
        return None, None

# ---------------------------
# Example Prediction Functions
# ---------------------------
def predict_score(model, input_features):
    if model:
        return model.predict([input_features])[0]
    return None

def predict_powerplay(model, encode_data, input_features):
    if model:
        input_tensor = torch.tensor([input_features], dtype=torch.float32)
        return model(input_tensor).item()
    return None

def predict_winner(model, input_features):
    if model:
        return model.predict([input_features])[0]
    return None

# ---------------------------
# Sidebar Navigation
# ---------------------------
st.sidebar.title("Navigation")
options = [
    "Data Analysis", 
    "Score Prediction", 
    "Player Battle", 
    "Powerplay Prediction", 
    "Winner Prediction"
]
choice = st.sidebar.radio("Go to", options)

# ---------------------------
# Page Functions (Stub Examples)
# ---------------------------
def show_data_analysis():
    deliveries, matches = load_analysis_data()
    if deliveries is not None and matches is not None:
        st.title("IPL Data Analysis")
        st.write("Deliveries Data Sample:")
        st.dataframe(deliveries.head())
        st.write("Matches Data Sample:")
        st.dataframe(matches.head())
        # Example plot
        fig = px.histogram(deliveries, x='total_runs', nbins=30)
        st.plotly_chart(fig)

def show_score_prediction():
    st.title("Score Prediction")
    model = load_score_prediction_model()
    # Example input
    team1_runs = st.number_input("Team 1 Current Score", min_value=0)
    overs = st.number_input("Overs Completed", min_value=0.0, step=0.1)
    if st.button("Predict Score"):
        predicted = predict_score(model, [team1_runs, overs])
        st.success(f"Predicted Final Score: {predicted}")

def show_player_battle():
    st.title("Player Battle")
    st.info("Feature coming soon!")

def show_powerplay_prediction():
    st.title("Powerplay Score Prediction")
    model, encode_data = load_powerplay_model()
    # Example input
    input_features = [0]*20  # Replace with actual feature extraction
    if st.button("Predict Powerplay Score"):
        predicted = predict_powerplay(model, encode_data, input_features)
        st.success(f"Predicted Powerplay Score: {predicted}")

def show_winner_prediction():
    st.title("Winner Prediction")
    model, historic = load_winner_prediction_model()
    # Example input
    input_features = [0]*10  # Replace with actual features
    if st.button("Predict Winner"):
        predicted = predict_winner(model, input_features)
        st.success(f"Predicted Winner: {predicted}")

# ---------------------------
# Navigation Logic
# ---------------------------
if choice == "Data Analysis":
    show_data_analysis()
elif choice == "Score Prediction":
    show_score_prediction()
elif choice == "Player Battle":
    show_player_battle()
elif choice == "Powerplay Prediction":
    show_powerplay_prediction()
elif choice == "Winner Prediction":
    show_winner_prediction()
