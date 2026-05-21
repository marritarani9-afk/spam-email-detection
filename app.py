import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Load dataset
data = pd.read_csv("data/spam.csv", encoding='latin-1')

# Keep only required columns
data = data[['v1', 'v2']]

# Rename columns
data.columns = ['label', 'message']

# Convert labels
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# Convert text into vectors
cv = CountVectorizer()
X = cv.fit_transform(data['message'])

# Output labels
y = data['label']

# Train model
model = MultinomialNB()
model.fit(X, y)

# Streamlit UI
st.title("Spam Email Detection System")

st.write("Enter a message below to check whether it is Spam or Not Spam.")

input_mail = st.text_area("Enter Message")

if st.button("Detect"):

    transformed_message = cv.transform([input_mail])

    prediction = model.predict(transformed_message)

    if prediction[0] == 1:
        st.error("Spam Message")
    else:
        st.success("Not Spam Message")