from nltk.translate.bleu_score import sentence_bleu
from difflib import SequenceMatcher

def compute_bleu(ref, pred):
    return sentence_bleu([list(ref)], list(pred))

def compute_accuracy(ref, pred):
    return float(ref == pred)

def compute_edit_distance(ref, pred):
    return 1 - SequenceMatcher(None, ref, pred).ratio()
