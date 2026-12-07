import nltk
from nltk import word_tokenize, sent_tokenize, pos_tag, WordNetLemmatizer 
from nltk import ISRIStemmer
from nltk.corpus import stopwords, wordnet
import string
import re
import emoji


ar_punc = '،؛؟«»…'
general_punc = string.punctuation
ar_punc_re = re.compile(f"[{re.escape(general_punc + ar_punc)}]")
diacritics = re.compile(r'[\u064B-\u0652\u0670\u0640]')   # tashkeel + tatweel

def normalize_ar(t):
    t = diacritics.sub('', t)
    t = re.sub('[إأآ]', 'ا', t)
    t = t.replace('ى', 'ي').replace('ة', 'ه')
    t = re.sub(r'(.)\1{2,}', r'\1', t)       # حلوووو -> حلو
    return t

keep_ar = {'ليست', 'مو', 'ما', 'مش', 'لا', 'لم', 'لن', 'ليس', 'غير'}
stop_ar = {normalize_ar(w) for w in stopwords.words('arabic')} - {normalize_ar(w) for w in keep_ar}


isri = ISRIStemmer()

lemmatizer = WordNetLemmatizer() #sentiment



keep_eng = {'no', 'not', 'nor', 'never'}
stop_eng = set(stopwords.words('english')) - keep_eng

from nltk import pos_tag_sents

def get_pos(tag):
    if tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('R'):
        return wordnet.ADV
    return wordnet.NOUN


def clean_basic(txt):
    txt = str(txt)
    txt = re.sub(r'<.*?>', ' ', txt)                  #html
    txt = re.sub(r'https?://\S+|www\.\S+', ' ', txt)  #urls
    txt = re.sub(r'\S+@\S+', ' ', txt)                #emails
    txt = re.sub(r'\d+', ' ', txt)                    #numbers
    txt = emoji.replace_emoji(txt, replace=' ')
    txt = re.sub(r'\s+', ' ', txt).strip()
    return txt

def preprocess_detection(txt):
    return clean_basic(txt)
    

def preprocess_ar_sentiment(txt):
    txt = clean_basic(txt)

    txt = normalize_ar(txt)

    tokens = word_tokenize(txt)

    tokens = [w for w in tokens if w not in stop_ar]

    return ' '.join(tokens)



def english_sentiment_batch(texts):

    token_lists = []

    for txt in texts:
        txt = clean_basic(txt)
        txt = re.sub(r"n't\b", " not", txt)
        token_lists.append(word_tokenize(txt))

    tagged_all = pos_tag_sents(token_lists)

    results = []

    for tagged in tagged_all:
        tokens = []

        for w, t in tagged:
            if w.isalpha() and w not in stop_eng:
                tokens.append(
                    lemmatizer.lemmatize(w, get_pos(t))
                )

        results.append(' '.join(tokens))

    return results
