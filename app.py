import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

model = load_model('next_word_model_100.h5')

with open('tokenizer.pkl','rb') as file:
    tk = pickle.load(file)


reverse_index = {idx:word for word,idx in tk.word_index.items()}

max_len = 166

def generate_text(seed_text,num_words = 10):
    text = seed_text
    for _ in range(num_words):
        seq = tk.texts_to_sequences([text])[0]
        padded = pad_sequences([seq],maxlen=max_len,padding='pre')
        preds = model.predict(padded,verbose=0)
        pos = np.argmax(preds)

        next_word = reverse_index.get(pos," ")

        text += " "+next_word
    return text

st.title("Next Word Prediction With Deep Learning")

seed = st.text_input("Enter the Starting Text : ",'Hello')

num_words = st.slider('Number of Words to Generate ',1,100,10)

if st.button('Generate'):
    result = generate_text(seed,num_words)
    st.write(result)   
