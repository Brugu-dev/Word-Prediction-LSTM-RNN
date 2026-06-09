"""
Train a next-word prediction model on multiple NLTK Gutenberg corpora.
Uses sparse categorical crossentropy (memory-efficient) and stacked GRU/LSTM.
"""

import argparse
import re

import nltk
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import Dense, Dropout, Embedding, GRU, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from predict_utils import MODEL_PATH, build_index_to_word, save_artifacts

GUTENBERG_CORPORA = [
    "shakespeare-hamlet.txt",
    "shakespeare-macbeth.txt",
    "shakespeare-caesar.txt",
    "milton-paradise.txt",
    "austen-sense.txt",
    "carroll-alice.txt",
    "blake-poems.txt",
    "bryant-stories.txt",
    "burgess-busterbrown.txt",
    "chesterton-ball.txt",
    "chesterton-brown.txt",
    "chesterton-thursday.txt",
    "edgeworth-parents.txt",
    "melville-moby_dick.txt",
    "whitman-leaves.txt",
]


def download_gutenberg():
    nltk.download("gutenberg", quiet=True)


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_corpus(file_ids=None):
    from nltk.corpus import gutenberg

    file_ids = file_ids or GUTENBERG_CORPORA
    chunks = []
    for file_id in file_ids:
        try:
            raw = gutenberg.raw(file_id)
            chunks.append(clean_text(raw))
            print(f"  loaded {file_id} ({len(raw):,} chars)")
        except OSError:
            print(f"  skipped {file_id} (not found)")

    if not chunks:
        raise RuntimeError("No corpus files could be loaded.")

    return "\n".join(chunks)


def sentence_chunks(text):
    sentences = re.split(r"[.!?\n]+", text)
    return [s.strip() for s in sentences if len(s.split()) >= 3]


def build_sequences(text, tokenizer, max_sequence_len):
    sequences = []
    for sentence in sentence_chunks(text):
        token_list = tokenizer.texts_to_sequences([sentence])[0]
        for i in range(1, len(token_list)):
            sequences.append(token_list[: i + 1])

    padded = pad_sequences(sequences, maxlen=max_sequence_len, padding="pre")
    x = padded[:, :-1]
    y = padded[:, -1]
    return x, y


def build_model(model_type, vocab_size, max_sequence_len, embedding_dim=128):
    context_len = max_sequence_len - 1
    rnn_layer = GRU if model_type == "gru" else LSTM

    model = Sequential(
        [
            Embedding(vocab_size, embedding_dim, input_length=context_len),
            rnn_layer(256, return_sequences=True),
            Dropout(0.3),
            rnn_layer(128),
            Dropout(0.2),
            Dense(vocab_size, activation="softmax"),
        ]
    )
    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    return model


def train(
    model_type="gru",
    vocab_size=12000,
    max_sequence_len=21,
    epochs=30,
    batch_size=128,
    corpus_files=None,
):
    download_gutenberg()

    print("Loading corpora...")
    text = load_corpus(corpus_files)
    print(f"Total cleaned text: {len(text):,} characters")

    tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>", filters="")
    tokenizer.fit_on_texts([text])
    total_words = min(vocab_size, len(tokenizer.word_index) + 1)
    print(f"Vocabulary size: {total_words:,}")

    print("Building training sequences...")
    x, y = build_sequences(text, tokenizer, max_sequence_len)
    print(f"Training samples: {len(x):,}")

    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    model = build_model(model_type, total_words, max_sequence_len)
    model.summary()

    callbacks = [
        EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True, verbose=1
        ),
        ModelCheckpoint(
            str(MODEL_PATH), monitor="val_loss", save_best_only=True, verbose=1
        ),
    ]

    print(f"\nTraining {model_type.upper()} model...")
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    index_to_word = build_index_to_word(tokenizer)
    meta = {
        "max_sequence_len": max_sequence_len,
        "model_type": model_type,
        "vocab_size": total_words,
        "corpora": corpus_files or GUTENBERG_CORPORA,
        "final_val_accuracy": float(history.history["val_accuracy"][-1]),
        "final_val_loss": float(history.history["val_loss"][-1]),
    }
    save_artifacts(tokenizer, index_to_word, meta)

    print(f"\nModel saved to {MODEL_PATH}")
    print(f"Validation accuracy: {meta['final_val_accuracy']:.4f}")
    print(f"Validation loss: {meta['final_val_loss']:.4f}")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train next-word prediction model")
    parser.add_argument(
        "--model",
        choices=["gru", "lstm"],
        default="gru",
        help="RNN architecture (default: gru)",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--vocab-size", type=int, default=12000)
    parser.add_argument("--seq-len", type=int, default=21)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    train(
        model_type=args.model,
        vocab_size=args.vocab_size,
        max_sequence_len=args.seq_len,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
