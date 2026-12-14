
import pandas as pd

file_path = "data/raw/sentiment140/training.1600000.processed.noemoticon.csv"

columns = ["sentiment", "id", "date", "query", "user", "text"]

df = pd.read_csv(file_path, encoding="latin-1", names=columns)

# Randomly select 50,000 tweets
df = df.sample(n=50000, random_state=42 )

print("Dataset Shape:", df.shape)

print("\nSentiment Distribution:")
print(df["sentiment"].value_counts())

print("\nSentiment Percentages:")
print(df["sentiment"].value_counts(normalize=True) * 100)



# Load Customer Support dataset

support_file = "data/raw/twcs/twcs.csv"

support_df = pd.read_csv(support_file, nrows=50000)

print("\nCustomer Support Dataset Shape:")
print(support_df.shape)

print("\nColumns:")
print(support_df.columns.tolist())

print("\nFirst 5 Tweets:")
print(support_df[["author_id", "inbound", "text"]].head())

print("\nMissing Values in Sentiment140:")
print(df.isnull().sum())

print("\nMissing Values in Customer Support:")
print(support_df.isnull().sum())


print("\nSentiment140 Duplicate Tweets:")
print(df.duplicated(subset=["id"]).sum())

print("\nCustomer Support Duplicate Tweets:")
print(support_df.duplicated(subset=["tweet_id"]).sum())

df = df.drop_duplicates(subset=["id"])

support_df = support_df.drop_duplicates(subset=["tweet_id"])

print("Sentiment140 Shape:", df.shape)
print("Customer Support Shape:", support_df.shape)