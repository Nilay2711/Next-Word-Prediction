# Next Word Prediction with LSTM

A word-level next-word prediction model built with TensorFlow/Keras and served through a Streamlit web app. Type a starting phrase, choose how many words to generate, and the model continues the text one word at a time.

## Demo

<!-- Add a screenshot or GIF of the Streamlit app here -->
<!-- ![App screenshot](assets/screenshot.png) -->

## How It Works

1. **Dataset:** 20,000 randomly sampled `short_description` entries from the [News Category Dataset](https://www.kaggle.com/datasets/rmisra/news-category-dataset) on Kaggle (HuffPost news).
2. **Tokenization:** A Keras `Tokenizer` with an `<OOV>` token builds a vocabulary of 29,282 words (29,283 including the padding index).
3. **Sequence generation:** Each description is split into n-gram prefixes. For example, "the cat sat" becomes `[the, cat]` and `[the, cat, sat]`. This produces 377,000 training sequences.
4. **Padding:** Sequences are pre-padded with zeros to a length of 167. The last token of each sequence is the label, and the preceding 166 tokens are the input.
5. **Training:** The model learns to predict the next word as a classification task over the whole vocabulary.
6. **Generation:** The app repeatedly predicts the most likely next word (greedy decoding), appends it to the text, and feeds the result back in.

## Model Architecture

| Layer     | Output Shape       | Parameters |
|-----------|--------------------|------------|
| Embedding | (None, 166, 128)   | 3,748,224  |
| LSTM      | (None, 256)        | 394,240    |
| Dense     | (None, 29283)      | 7,525,731  |

- **Total parameters:** 11,668,195
- **Loss:** sparse categorical cross-entropy
- **Optimizer:** Adam
- **Batch size:** 64
- **Epochs:** 30
- **Hardware:** Google Colab, T4 GPU

## Results

| Metric              | Value                                 |
|---------------------|---------------------------------------|
| Training accuracy   | 77.2% (epoch 30)                      |
| Validation accuracy | 9.1% (epoch 30), peak 13.3% (epoch 4) |

The model **overfits heavily**. Validation loss was lowest around epoch 2 and rose steadily afterward, while training accuracy kept climbing. The model memorizes training phrases well but generalizes poorly to unseen text. See [Future Improvements](#future-improvements).

## Project Structure

```
├── app.py                    # Streamlit web app
├── main.ipynb                # Data prep, training, and saving
├── next_word_model_100.h5    # Trained model
├── tokenizer.pkl             # Fitted Keras tokenizer
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone <your-repo-url>
cd <your-repo-name>
pip install -r requirements.txt
```

## Usage

### Run the app

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints in your terminal. Enter a starting phrase, pick the number of words to generate (1–100), and click **Generate**.

### Retrain the model

Open `main.ipynb` in Jupyter or Google Colab and run all cells. The notebook downloads the dataset with `kagglehub`, which may require Kaggle API credentials. It saves `next_word_model_100.h5` and `tokenizer.pkl`. A GPU is strongly recommended; each epoch took about 140 seconds on a Colab T4.

## Limitations

- **Overfitting:** Validation accuracy is low, so predictions on new phrases are often generic or off-topic.
- **Greedy decoding:** Always picking the top word can produce repetitive loops.
- **Text normalization:** The tokenizer lowercases text and strips punctuation, so the output has neither.
- **Unknown words:** Words not seen in training map to `<OOV>`.
- **Domain:** The model was trained only on news descriptions, so its output reflects that style.

## Future Improvements

- Add `EarlyStopping` on validation loss, plus dropout or recurrent dropout
- Train on more data (only 20,000 of the dataset's records were used)
- Replace greedy decoding with temperature or top-k sampling
- Save in the native `.keras` format instead of legacy HDF5
- Try a Transformer-based model for comparison

## Tech Stack

Python · TensorFlow / Keras · Streamlit · NumPy · pandas · scikit-learn · kagglehub

## Acknowledgements

- Dataset: [News Category Dataset](https://www.kaggle.com/datasets/rmisra/news-category-dataset) by Rishabh Misra on Kaggle

## License

<!-- Choose a license, e.g. MIT, and add a LICENSE file -->