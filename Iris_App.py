import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

df = pd.read_csv ('IRIS.csv')

train, test = train_test_split (df, test_size = .20)

x_df = df.drop ('species', axis = 1)

X_train = train[x_df.columns]
y_train = train.species
X_test = test[x_df.columns]
y_test = test.species

model = LogisticRegression()
model.fit (X_train, y_train)
prediction = model.predict (X_test)
accuracy = accuracy_score (prediction, y_test)

import streamlit as st
import joblib
from joblib import dump

model_name = 'Model.joblib'

#joblib.dump (model, model_name)

@st.cache_resource
def load_model():
    loaded_model = joblib.load(model_name)
    return loaded_model

model = load_model()
st.title ('IRIS Model')

# Sliders for prediction
feature1 = st.slider ('Sepal Length', 4.0, 8.0)
feature2 = st.slider ('Sepal Width', 2.0, 4.5)
feature3 = st.slider ('Petal Length', 1.0, 7.0)
feature4 = st.slider ('Petal Width', 0.0, 2.5)


# Prepare input data (adjust based on your model's required format)
input_data = pd.DataFrame([[feature1, feature2, feature3, feature4]], columns=['sepal_length','sepal_width','petal_length','petal_width'])

# Make prediction when a button is clicked
if st.button('Predict'):
    prediction = model.predict(input_data)
    st.subheader(f'Prediction: {prediction[0]}')
