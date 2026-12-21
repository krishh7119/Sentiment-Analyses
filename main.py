import pandas as pd
import re
import nltk
from nltk.tokenize import word_tokenize
nltk.download('punkt_tab')
from nltk.corpus import stopwords
nltk.download('stopwords')
from nltk.stem import WordNetLemmatizer
nltk.download('wordnet')
nltk.download('omw-1.4')
from nltk import pos_tag
from nltk.corpus import wordnet
nltk.download('averaged_perceptron_tagger_eng')


file_path = "data/raw/sentiment140/training.1600000.processed.noemoticon.csv"
columns = ["sentiment", "id", "date", "query", "user", "text"]
df = pd.read_csv(file_path, encoding="latin-1", names=columns)
df = df.sample(n=50000, random_state=42 )


support_file = "data/raw/twcs/twcs.csv"
support_df = pd.read_csv(support_file, nrows=50000)


df = df.drop_duplicates(subset=["id"])
support_df = support_df.drop_duplicates(subset=["tweet_id"])


df["text"] = df["text"].str.lower()
support_df["text"] = support_df["text"].str.lower()


df["text"] = df["text"].str.replace(r"http\S+|www\.\S+", "", regex=True)
support_df["text"] = support_df["text"].str.replace(r"http\S+|www\.\S+", "", regex=True)


df["text"] = df["text"].str.replace(r"\s+", " ", regex=True).str.strip()
support_df["text"] = support_df["text"].str.replace(r"\s+", " ", regex=True).str.strip()


df["text"] = df["text"].str.replace(r"[^\w\s#@!?]", "", regex=True)
support_df["text"] = support_df["text"].str.replace(r"[^\w\s#@!?]", "", regex=True)


df["tokens"] = df["text"].apply(word_tokenize)
support_df["tokens"] = support_df["text"].apply(word_tokenize)


stop_words = set(stopwords.words('english'))
stop_words = stop_words - {'not', 'no', 'nor', 'never'}


def remove_stopwords(tokens):
    cleaned_tokens = []

    for word in tokens:
        if word not in stop_words:
            cleaned_tokens.append(word)

    return cleaned_tokens



df["tokens"] = df["tokens"].apply(remove_stopwords)
support_df["tokens"] = support_df["tokens"].apply(remove_stopwords)


def get_wordnet_pos(word):
    tag = pos_tag([word])[0][1]

    if tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('N'):
        return wordnet.NOUN
    elif tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN



lemmatizer = WordNetLemmatizer()

def lemmatize_tokens(tokens):
    lemmatized_tokens = []

    for word in tokens:
        pos = get_wordnet_pos(word)
        lemmatized_word = lemmatizer.lemmatize(word, pos)
        lemmatized_tokens.append(lemmatized_word)

    return lemmatized_tokens


df["tokens"] = df["tokens"].apply(lemmatize_tokens)
support_df["tokens"] = support_df["tokens"].apply(lemmatize_tokens)



print("\nDataset Shape:")
print(df.shape)
print(support_df.shape)



print("\nSentiment Distribution:")
print(df["sentiment"].value_counts())
print(support_df["inbound"].value_counts())

print("\nMissing Tokens:")
print(df["tokens"].isnull().sum())
print(support_df["tokens"].isnull().sum())

print("\nProcessed Tweets:")
print(df[["text", "tokens"]].head(5).to_string(index=False))
print(support_df[["text", "tokens"]].head(5).to_string(index=False))