# app.py
import streamlit as st
import pandas as pd
import os
from starclass.data_gen import generate_synthetic_stellar_dataset
from starclass.model import load_artifacts, predict

st.set_page_config(page_title='StarClassify', layout='wide', page_icon='⭐')
st.title('StarClassify — Stellar Spectral Class Predictor')

st.sidebar.header('Create input star')
temp = st.sidebar.slider('Temperature (K)', 2000, 60000, 5500)
lum = st.sidebar.number_input('Luminosity (L_sol)', value=1.0, format='%.4f')
rad = st.sidebar.number_input('Radius (R_sol)', value=1.0, format='%.4f')
color = st.sidebar.slider('Color index (B-V)', -0.5, 2.0, 0.65)
logg = st.sidebar.slider('log(g)', 0.0, 5.0, 4.5)

input_df = pd.DataFrame([{
    'temperature_k': temp,
    'luminosity_sol': lum,
    'radius_sol': rad,
    'color_index_bv': color,
    'logg': logg
}])

st.subheader('Input features')
st.dataframe(input_df)

if os.path.exists('model/star_rf_artifacts.joblib'):
    artifacts = load_artifacts('model/star_rf_artifacts.joblib')
    pred = predict(artifacts, input_df)
    st.success(f'Predicted spectral class: {pred[0]}')
else:
    st.info('No trained model found. Run python train.py to train, or generate sample dataset below.')
    if st.button('Generate sample dataset'):
        df = generate_synthetic_stellar_dataset(n_samples=500)
        st.dataframe(df.head())
        st.download_button('Download sample dataset CSV', df.to_csv(index=False), file_name='star_synth_sample.csv')
