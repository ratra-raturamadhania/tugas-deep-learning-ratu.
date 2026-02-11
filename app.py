from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
from transformers import pipeline

app = Flask(__name__)
CORS(app)

# Load Models
model_logika = load_model('model_logika_xor.h5')
model_kata = load_model('model_bi_lstm_kata.h5')
model_saham = load_model('model_lstm_saham.h5')
with open('tokenizer_kata.pkl', 'rb') as h:
    tokenizer_kata = pickle.load(h)
generator_transformer = pipeline('text-generation', model='gpt2')

@app.route('/predict_logika', methods=['POST'])
def predict_logika():
    data = request.json['input']
    pred = model_logika.predict(np.array([data]), verbose=0)
    return jsonify({"hasil": int(pred[0][0] > 0.5)})

@app.route('/prediksi_kata', methods=['POST'])
def prediksi_kata():
    txt = request.json['sequence']
    tokens = tokenizer_kata.texts_to_sequences([txt])[0]
    padded = pad_sequences([tokens], maxlen=20, padding='pre')
    pred = np.argmax(model_kata.predict(padded, verbose=0), axis=-1)[0]
    res = next((w for w, i in tokenizer_kata.word_index.items() if i == pred), "")
    return jsonify({"kata_prediksi": res})

@app.route('/prediksi_saham', methods=['POST'])
def prediksi_saham():
    data = request.json['data_historis']
    # Reshape ke (1, 10, 1) sesuai input LSTM Saham
    arr = np.array(data).reshape(1, 10, 1)
    pred = model_saham.predict(arr, verbose=0)
    return jsonify({"hasil": float(pred[0][0])})

@app.route('/compare_llm', methods=['POST'])
def compare_llm():
    txt = request.json['text']
    # LSTM Result
    tokens = tokenizer_kata.texts_to_sequences([txt])[0]
    padded = pad_sequences([tokens], maxlen=20, padding='pre')
    idx = np.argmax(model_kata.predict(padded, verbose=0), axis=-1)[0]
    res_lstm = next((w for w, i in tokenizer_kata.word_index.items() if i == idx), "??")
    # Transformer Result
    res_trans = generator_transformer(txt, max_length=25)[0]['generated_text']
    return jsonify({"bi_lstm": res_lstm, "transformer": res_trans})

if __name__ == '__main__':
    app.run(debug=True, port=5000)