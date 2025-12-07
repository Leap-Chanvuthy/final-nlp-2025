import pickle
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

def build_tokenizers(train_df, input_col, target_col, char_level=True):
    input_tokenizer = Tokenizer(char_level=char_level)
    input_tokenizer.fit_on_texts(train_df[input_col])

    target_tokenizer = Tokenizer(char_level=char_level)
    target_tokenizer.fit_on_texts(train_df[target_col])

    return input_tokenizer, target_tokenizer

def encode_sequences(tokenizer, texts, max_len):
    seqs = tokenizer.texts_to_sequences(texts)
    return pad_sequences(seqs, maxlen=max_len, padding='post')

def decode_sequence(tokenizer, seq):
    reverse_map = {v:k for k,v in tokenizer.word_index.items()}
    return ''.join([reverse_map.get(idx, '') for idx in seq if idx != 0])

def save_tokenizers(tokenizer_dict, path):
    with open(path, 'wb') as f:
        pickle.dump(tokenizer_dict, f)

def load_tokenizers(path):
    with open(path, 'rb') as f:
        return pickle.load(f)
