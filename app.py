import streamlit as st

from predict_utils import load_artifacts, predict_top_k

st.set_page_config(
    page_title="Next Word Predictor",
    page_icon="✨",
    layout="centered",
)

st.title("Next Word Prediction")
st.caption("GRU/LSTM model trained on classic literature — pick from multiple suggestions")


@st.cache_resource
def load_model_artifacts():
    return load_artifacts()


try:
    model, tokenizer, index_to_word, meta = load_model_artifacts()
except Exception as exc:
    st.error(
        "Could not load the model. Run `python train.py` first to train and save artifacts."
    )
    st.exception(exc)
    st.stop()

model_type = meta.get("model_type", "rnn").upper()
vocab_size = meta.get("vocab_size", len(tokenizer.word_index) + 1)
max_sequence_len = meta["max_sequence_len"]

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Number of suggestions", min_value=3, max_value=15, value=8)
    auto_predict = st.toggle("Predict as you type", value=True)
    st.divider()
    st.markdown(f"**Architecture:** {model_type}")
    st.markdown(f"**Vocabulary:** {vocab_size:,} words")
    st.markdown(f"**Context window:** {max_sequence_len - 1} words")

if "input_text" not in st.session_state:
    st.session_state.input_text = "to be or not to"

input_text = st.text_input(
    "Enter a phrase",
    value=st.session_state.input_text,
    placeholder="Start typing and see word suggestions below...",
    key="phrase_input",
)
st.session_state.input_text = input_text

should_predict = auto_predict or st.button("Get suggestions", type="primary")

if should_predict and input_text.strip():
    predictions = predict_top_k(
        model,
        tokenizer,
        index_to_word,
        input_text,
        max_sequence_len,
        top_k=top_k,
    )

    if not predictions:
        st.warning("No predictions — try words that appear in the training corpus.")
    else:
        st.subheader("Suggested next words")
        st.markdown("Click a word to append it to your phrase.")

        cols = st.columns(min(top_k, 5))
        for i, pred in enumerate(predictions):
            col = cols[i % len(cols)]
            label = f"{pred['word']}\n{pred['probability'] * 100:.1f}%"
            if col.button(label, key=f"suggest_{i}_{pred['word']}"):
                st.session_state.input_text = f"{input_text.rstrip()} {pred['word']}"
                st.rerun()

        st.divider()
        st.markdown("**Ranked predictions**")
        for rank, pred in enumerate(predictions, start=1):
            st.progress(
                min(pred["probability"], 1.0),
                text=f"#{rank} **{pred['word']}** — {pred['probability'] * 100:.2f}%",
            )

        best = predictions[0]
        st.success(f"Top pick: **{best['word']}** ({best['probability'] * 100:.1f}% confidence)")

elif not input_text.strip():
    st.info("Type a phrase above to see next-word suggestions.")

with st.expander("Example phrases to try"):
    examples = [
        "to be or not to",
        "all the world's a stage",
        "it was the best of times",
        "call me ishmael",
        "once upon a time",
        "the king hath",
    ]
    for example in examples:
        if st.button(example, key=f"ex_{example}"):
            st.session_state.input_text = example
            st.rerun()
