from nltk.corpus import wordnet
import nltk
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('punkt')
nltk.download('punkt_tab')
import random

def shuffle_words(text):
    words = nltk.word_tokenize(text)
    random.shuffle(words)
    return ' '.join(words)

prompt = "I enjoy studying artificial intelligence"
modified_prompt = shuffle_words(prompt)
print(modified_prompt)