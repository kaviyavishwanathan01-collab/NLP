import json
import re
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

with open("poems.json","r") as file:
    data = json.load(file)
print("=================================")
print("POEM SENTIMENT ANALYZER")
print("=================================")
print("dataset loaded successfully")

df = pd.DataFrame(data)
print("==================================")
print("DATASET INFORMATION")
print("===================================")
print("TOTAL POEMS : ", len(df))
print("sentiment class : ")
for sentiment in df["sentiment"].unique():
    print(sentiment)
print("class distribution : ")
print(df["sentiment"].value_counts())


stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    words = [lemmatizer.lemmatize(word) for word in words]
    text = " ".join(words)
    return text

print ("===========================")
print("NLP TEXT CLEANING")
print("============================")
df["processed_poem"] = df["poem_text"].apply(preprocess_text)
print("---------- NLP PREPROCESSING COMPLETED ----------") 
print("ORIGINAL POEM : ")
print(df["poem_text"][0])
print("PROCESSED POEM : ")
print(df["processed_poem"][0])

print("================================")
print("TF-IDF FEATURE EXTRACTION")
print("=================================")
tfidf = TfidfVectorizer()
x = tfidf.fit_transform(df["processed_poem"])
print("-------------TF-IDF encoding completed--------------")
print("Number of features:", len(tfidf.get_feature_names_out()))

print("======================")
print("SENTIMENT ENCODING")
print("=======================")
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df["sentiment"])
print("-------- SENTIMENT ENCODING COMPLETED -------")
print("ORIGINAL SENTIMENTS : ")
print(df["sentiment"].unique())
print("ENCODED VALUES : ")
print(y)

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)
print("=======================")
print("TRAIN AND TEST SPLIT")
print("=======================")
print("Training samples:", x_train.shape[0])
print("Testing samples :", x_test.shape[0])


print("========================")
print("NAIVE BAYES MODEL")
print("========================")
model = MultinomialNB()
model.fit(x_train,y_train)
print("Naive Bayes training completed.")

y_pred = model.predict(x_test)

print("============================")
print("CLASSIFICATION REPORT")
print("============================")
print(classification_report(y_test, y_pred, target_names = label_encoder.classes_))

print("============================")
print("ENTER NEW POEM")
print("=============================")
new_poem = input("ENTER YOUR POEM : ")

processed_new_poem = preprocess_text(new_poem)
print("====================")
print("PROCESSED POEM : ")
print(processed_new_poem)

new_poem_tfidf = tfidf.transform([processed_new_poem])
prediction = model.predict(new_poem_tfidf)
predicted_sentiment = label_encoder.inverse_transform(prediction)

print("==============================")
print("SENTIMENT RESULT")
print("==============================")
print("PREDICTED SENTIMENT : ", predicted_sentiment)

print("=========================")
print("RELATED POEM")
print("==========================")
related_poem = df[df["sentiment"]==predicted_sentiment[0]]
sample_poem = related_poem["poem_text"].iloc[0]
print("RELATED POEM : ")
print(sample_poem)

print("=====================================================")
print("-------- PROGRAM COMPLETED ---------")
print("=====================================================")