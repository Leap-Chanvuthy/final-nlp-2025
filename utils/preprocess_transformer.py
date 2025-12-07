import pickle
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Add special tokens for Transformer
START_TOKEN = '<s>'
END_TOKEN = '</s>'

def build_tokenizers(train_df, input_col, target_col, char_level=True):
    input_tokenizer = Tokenizer(char_level=char_level, filters='')
    input_tokenizer.fit_on_texts(train_df[input_col])

    target_tokenizer = Tokenizer(char_level=char_level, filters='')
    # include start and end tokens
    texts_with_tokens = [START_TOKEN + text + END_TOKEN for text in train_df[target_col]]
    target_tokenizer.fit_on_texts(texts_with_tokens)

    return input_tokenizer, target_tokenizer

def encode_sequences(tokenizer, texts, max_len, add_tokens=False):
    # optionally add start/end tokens
    if add_tokens:
        texts = [START_TOKEN + t + END_TOKEN for t in texts]
    seqs = tokenizer.texts_to_sequences(texts)
    return pad_sequences(seqs, maxlen=max_len, padding='post')

def decode_sequence(tokenizer, seq):
    reverse_map = {v: k for k, v in tokenizer.word_index.items()}
    # ignore 0 and special tokens
    return ''.join([reverse_map.get(idx, '') for idx in seq if idx != 0 and reverse_map.get(idx, '') not in [START_TOKEN, END_TOKEN]])

def save_tokenizers(tokenizer_dict, path):
    with open(path, 'wb') as f:
        pickle.dump(tokenizer_dict, f)

def load_tokenizers(path):
    with open(path, 'rb') as f:
        return pickle.load(f)
