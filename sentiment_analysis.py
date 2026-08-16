import pandas as pd

data = {
    "text": [
        "I love this product",
        "This product is amazing",
        "Very good experience",
        "I am happy with this service",
        "Excellent product",
        "I really like it",
        "This is wonderful",
        "Very nice experience",
        
        "I hate this product",
        "This product is terrible",
        "Very bad experience",
        "I am unhappy with this service",
        "Worst product ever",
        "I don't like it",
        "This is horrible",
        "Very disappointing"
    ],

    "sentiment": [
        "positive",
        "positive",
        "positive",
        "positive",
        "positive",
        "positive",
        "positive",
        "positive",

        "negative",
        "negative",
        "negative",
        "negative",
        "negative",
        "negative",
        "negative",
        "negative"
    ]
}

df = pd.DataFrame(data)

print(df)

X = df["text"]
y = df["sentiment"]

print("X:")
print(X)

print("\ny:")
print(y)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

print("Training data:", len(X_train))
print("Testing data:", len(X_test))

from sklearn.feature_extraction.text import TfidfVectorizer
vectorizer = TfidfVectorizer()

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

from sklearn.linear_model import LogisticRegression
model = LogisticRegression()

model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf)

print("Actual:")
print(y_test.values)

print("\nPredicted:")
print(y_pred)

from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

new_text = ["I really love this service"]

new_text_tfidf = vectorizer.transform(new_text)

prediction = model.predict(new_text_tfidf)

print("\nNew Text:")
print(new_text[0])

print("Predicted Sentiment:")
print(prediction[0])

# 10. Take input from user

user_text = input("\nEnter a sentence: ")

user_text_tfidf = vectorizer.transform([user_text])

user_prediction = model.predict(user_text_tfidf)

print("Predicted Sentiment:", user_prediction[0])