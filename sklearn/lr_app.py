import streamlit as st
import pandas as pd
import numpy as np
import sklearn
import pickle
model = pickle.load(open('linear_regression_model.pk1', 'rb'))
st.title('Sklearn Linear Regression Model')
age = st.number_input('Enter your age ')
cls=st.number_input('Enter your class ')
tst1=st.number_input('Enter First Test mark ')
tst2=st.number_input('Enter Second Test mark ')
if st.button('Predict'):
    features = np.array([[age,cls,tst1,tst2]])
    results = model.predict(features).reshape(1, -1)
    st.write("Predicted Test Score", results[0])
