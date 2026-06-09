import json
import pickle
from pathlib import Path

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

MODEL_PATH = Path("next_word_model.keras")
LEGACY_MODEL_PATH = Path("next_word_lstm.h5")
TOKENIZER_PATH = Path("tokenizer.pickle")
INDEX_TO_WORD_PATH = Path("index_to_word.pickle")
META_PATH = Path("model_meta.json")


def build_index_to_word(tokenizer):
    return {index: word for word, index in tokenizer.word_index.items()}


def save_artifacts(tokenizer, index_to_word, meta):
    with open(TOKENIZER_PATH, "wb") as handle:
        pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
    with open(INDEX_TO_WORD_PATH, "wb") as handle:
        pickle.dump(index_to_word, handle, protocol=pickle.HIGHEST_PROTOCOL)
    with open(META_PATH, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)


def load_artifacts():
    model_path = MODEL_PATH if MODEL_PATH.exists() else LEGACY_MODEL_PATH
    model = load_model(model_path)

    with open(TOKENIZER_PATH, "rb") as handle:
        tokenizer = pickle.load(handle)

    if INDEX_TO_WORD_PATH.exists():
        with open(INDEX_TO_WORD_PATH, "rb") as handle:
            index_to_word = pickle.load(handle)
    else:
        index_to_word = build_index_to_word(tokenizer)

    if META_PATH.exists():
        with open(META_PATH, "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        max_sequence_len = meta["max_sequence_len"]
    else:
        max_sequence_len = model.input_shape[1] + 1
        meta = {
            "max_sequence_len": max_sequence_len,
            "model_type": "lstm",
            "vocab_size": len(tokenizer.word_index) + 1,
        }

    return model, tokenizer, index_to_word, meta


def _prepare_sequence(tokenizer, text, max_sequence_len):
    token_list = tokenizer.texts_to_sequences([text.lower()])[0]
    if not token_list:
        return None

    context_len = max_sequence_len - 1
    if len(token_list) >= max_sequence_len:
        token_list = token_list[-context_len:]
    return pad_sequences([token_list], maxlen=context_len, padding="pre")


def predict_top_k(model, tokenizer, index_to_word, text, max_sequence_len, top_k=5):
    token_list = pad_input = _prepare_sequence(tokenizer, text, max_sequence_len)
    if pad_input is None:
        return []

    predicted = model.predict(pad_input, verbose=0)[0]
    top_indices = np.argsort(predicted)[-top_k:][::-1]

    results = []
    for idx in top_indices:
        word = index_to_word.get(int(idx))
        if word:
            results.append({"word": word, "probability": float(predicted[idx])})
    return results


def predict_next_word(model, tokenizer, index_to_word, text, max_sequence_len):
    predictions = predict_top_k(
        model, tokenizer, index_to_word, text, max_sequence_len, top_k=1
    )
    return predictions[0]["word"] if predictions else None
