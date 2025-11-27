import numpy as np
import re

def tokenize(sentence):
    """
    تقسيم الجملة إلى كلمات (يدعم عربي وإنجليزي بشكل بسيط)
    """
    return re.findall(r"\w+", sentence.lower(), flags=re.UNICODE)

def stem(word):
    """
    للتبسيط: نرجّع الكلمة نفسها بس lowercase
    هذا مناسب لمشروع بسيط بالعربي والإنجليزي
    """
    return word.lower()

def bag_of_words(tokenized_sentence, all_words):
    tokenized_sentence = [stem(w) for w in tokenized_sentence]
    bag = np.zeros(len(all_words), dtype=np.float32)
    for idx, w in enumerate(all_words):
        if w in tokenized_sentence:
            bag[idx] = 1.0
    return bag
