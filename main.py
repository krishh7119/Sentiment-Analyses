import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
from nltk.corpus import wordnet
import matplotlib.pyplot as plt
import contractions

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


df["text"] = df["text"].apply(contractions.fix)
support_df["text"] = support_df["text"].apply(contractions.fix)


df["text"] = df["text"].str.replace(r"http\S+|www\.\S+", "", regex=True)
support_df["text"] = support_df["text"].str.replace(r"http\S+|www\.\S+", "", regex=True)



df["text"] = df["text"].str.replace(r"[^\w\s#@!?]", " ", regex=True)
support_df["text"] = support_df["text"].str.replace(r"[^\w\s#@!?]", " ", regex=True)


df["text"] = df["text"].str.replace(r"@\w+", "", regex=True)
support_df["text"] = support_df["text"].str.replace(r"@\w+", "", regex=True)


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



lemmatizer = WordNetLemmatizer()

def lemmatize_tokens(tokens):

    tagged_words = pos_tag(tokens)

    lemmatized_tokens = []

    for word, tag in tagged_words:

        if tag.startswith('J'):
            pos = wordnet.ADJ

        elif tag.startswith('V'):
            pos = wordnet.VERB

        elif tag.startswith('N'):
            pos = wordnet.NOUN

        elif tag.startswith('R'):
            pos = wordnet.ADV

        else:
            pos = wordnet.NOUN

        lemmatized_word = lemmatizer.lemmatize(word, pos)

        lemmatized_tokens.append(lemmatized_word)

    return lemmatized_tokens



df["tokens"] = df["tokens"].apply(lemmatize_tokens)
support_df["tokens"] = support_df["tokens"].apply(lemmatize_tokens)


sentiment_counts = df["sentiment"].value_counts().sort_index()

plt.figure(figsize=(7, 5))

plt.bar(
    ["Negative", "Positive"],
    sentiment_counts.values
)

plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Tweets")

plt.show()
