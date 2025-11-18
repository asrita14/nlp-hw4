import datasets
from datasets import load_dataset, concatenate_datasets
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet
from nltk import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer

random.seed(0)


def example_transform(example):
    example["text"] = example["text"].lower()
    return example


### Rough guidelines --- typos
# For typos, you can try to simulate nearest keys on the QWERTY keyboard for some of the letter (e.g. vowels)
# You can randomly select each word with some fixed probability, and replace random letters in that word with one of the
# nearest keys on the keyboard. You can vary the random probablity or which letters to use to achieve the desired accuracy.


### Rough guidelines --- synonym replacement
# For synonyms, use can rely on wordnet (already imported here). Wordnet (https://www.nltk.org/howto/wordnet.html) includes
# something called synsets (which stands for synonymous words) and for each of them, lemmas() should give you a possible synonym word.
# You can randomly select each word with some fixed probability to replace by a synonym.


def custom_transform(example):
    ################################
    ##### YOUR CODE BEGINGS HERE ###
    # We combine:
    # 1. Synonym replacement using WordNet
    # 2. Random typos on some characters

    text = example["text"]

    # Tokenize into words
    tokens = word_tokenize(text)
    detok = TreebankWordDetokenizer()

    # QWERTY keyboard neighbors for typo simulation
    keyboard_neighbors = {
        "a": ["s", "q", "w", "z"],
        "b": ["v", "g", "h", "n"],
        "c": ["x", "d", "f", "v"],
        "d": ["s", "e", "r", "f", "c", "x"],
        "e": ["w", "s", "d", "r"],
        "f": ["d", "r", "t", "g", "v", "c"],
        "g": ["f", "t", "y", "h", "b", "v"],
        "h": ["g", "y", "u", "j", "n", "b"],
        "i": ["u", "j", "k", "o"],
        "j": ["h", "u", "i", "k", "m", "n"],
        "k": ["j", "i", "o", "l", "m"],
        "l": ["k", "o", "p"],
        "m": ["n", "j", "k"],
        "n": ["b", "h", "j", "m"],
        "o": ["i", "k", "l", "p"],
        "p": ["o", "l"],
        "q": ["w", "a"],
        "r": ["e", "d", "f", "t"],
        "s": ["a", "w", "e", "d", "x", "z"],
        "t": ["r", "f", "g", "y"],
        "u": ["y", "h", "j", "i"],
        "v": ["c", "f", "g", "b"],
        "w": ["q", "a", "s", "e"],
        "x": ["z", "s", "d", "c"],
        "y": ["t", "g", "h", "u"],
        "z": ["a", "s", "x"],
    }

    def get_synonym(word):
        """Return a random synonym for `word` if available, else None."""
        synsets = wordnet.synsets(word)
        if not synsets:
            return None
        candidates = []
        for syn in synsets:
            for lemma in syn.lemmas():
                lemma_name = lemma.name().replace("_", " ")
                # avoid trivial identity
                if lemma_name.lower() != word.lower():
                    candidates.append(lemma_name)
        if not candidates:
            return None
        return random.choice(candidates)

    new_tokens = []
    for tok in tokens:
        # Synonym replacement (~35% of alphabetic tokens)
        if tok.isalpha() and random.random() < 0.35:
            syn = get_synonym(tok)
            if syn is not None:
                # preserve capitalization
                if tok[0].isupper():
                    syn = syn.capitalize()
                new_tokens.append(syn)
                continue

        # Typo insertion (~25% of alphabetic tokens, length > 2)
        if tok.isalpha() and random.random() < 0.25 and len(tok) > 2:
            idx = random.randrange(len(tok))
            ch = tok[idx].lower()
            if ch in keyboard_neighbors:
                replacement = random.choice(keyboard_neighbors[ch])
                if tok[idx].isupper():
                    replacement = replacement.upper()
                tok = tok[:idx] + replacement + tok[idx + 1 :]

        new_tokens.append(tok)

    transformed_text = detok.detokenize(new_tokens)
    example["text"] = transformed_text


    ##### YOUR CODE ENDS HERE ######

    return example
