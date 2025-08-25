import random
import nltk
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download nltk data (only first time)
# nltk.download('punkt')

# Sample dataset (you can expand this)
corpus = [
    "hello how are you",
    "i am fine thank you",
    "what is your name",
    "i am a chatbot created in python",
    "how can you help me",
    "i can chat with you and answer basic questions",
    "bye",
    "goodbye see you later",
    "how old are you",
     # personal info
    "what is your name",
    "i am a chatbot created in python",
    "i was created by rehan",
     # abilities
    "how can you help me",
    "i can chat with you and answer basic questions",
    "what can you do",
     # emotions
    "i am sad",
    "i am here for you dont worry everything will be okay",
    "i am happy",
    "thats great to hear",
]

# Vectorize the text
vectorizer = CountVectorizer().fit_transform(corpus)
vectors = vectorizer.toarray()

def chatbot_response(user_input):
    # Add user input to compare
    user_vec = CountVectorizer().fit(corpus).transform([user_input]).toarray()
    # Calculate similarity
    similarity = cosine_similarity(user_vec, vectors)
    index = similarity.argmax()
    
    # Pick best response
    return corpus[index]

print("🤖 Chatbot is running! Type 'exit' to quit.")

while True:
    user = input("You: ")
    if user.lower() == "exit":
        print("Bot: Goodbye! 👋")
        break
    response = chatbot_response(user.lower())
    print("Bot:", response)

