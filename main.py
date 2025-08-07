import random
import json
import pickle
import spacy
import numpy as np

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import SGD

# Load spaCy English model
nlp = spacy.load("en_core_web_sm")

# Load intents JSON
with open("intents.json", "r") as file:
    intents = json.load(file)

words = []
classes = []
documents = []

ignore_tokens = ["?", "!", ".", ","]

# Preprocessing: Tokenize and lemmatize
for intent in intents["intents"]:
    for pattern in intent["patterns"]:
        doc = nlp(pattern.lower())
        token_list = [token.lemma_ for token in doc if token.text not in ignore_tokens]

        words.extend(token_list)
        documents.append((token_list, intent["tag"]))

        if intent["tag"] not in classes:
            classes.append(intent["tag"])

# Deduplicate and sort
words = sorted(set(words))
classes = sorted(set(classes))

# Save words and classes for use in chatbot
pickle.dump(words, open("words.pkl", "wb"))
pickle.dump(classes, open("classes.pkl", "wb"))

# Prepare training data
training = []
output_empty = [0] * len(classes)

for doc in documents:
    bag = []
    pattern_words = doc[0]

    for word in words:
        bag.append(1 if word in pattern_words else 0)

    output_row = list(output_empty)
    output_row[classes.index(doc[1])] = 1

    training.append([bag, output_row])

# Shuffle and convert to np arrays
random.shuffle(training)
training = np.array(training, dtype=object)

X_train = np.array(list(training[:, 0]))
y_train = np.array(list(training[:, 1]))

# Build model
model = Sequential()
model.add(Dense(128, input_shape=(len(X_train[0]),), activation="relu"))
model.add(Dropout(0.5))
model.add(Dense(64, activation="relu"))
model.add(Dropout(0.5))
model.add(Dense(len(y_train[0]), activation="softmax"))

# Compile model
sgd = SGD(learning_rate=0.01, decay=1e-6, momentum=0.9, nesterov=True)
model.compile(loss="categorical_crossentropy", optimizer=sgd, metrics=["accuracy"])

# Train model
model.fit(X_train, y_train, epochs=200, batch_size=5, verbose=1)

# Save model
model.save("chatbot_model.h5")
print("Model trained and saved!")

import numpy as np
import random
import json
import pickle
import spacy
from tensorflow.keras.models import load_model

# Load model and data
model = load_model("chatbot_model.h5")
intents = json.loads(open("intents.json").read())
words = pickle.load(open("words.pkl", "rb"))
classes = pickle.load(open("classes.pkl", "rb"))

nlp = spacy.load("en_core_web_sm")

def clean_up_sentence(sentence):
    doc = nlp(sentence.lower())
    return [token.lemma_ for token in doc if token.text not in ["?", "!", ".", ","]]

def bow(sentence, words):
    sentence_words = clean_up_sentence(sentence)
    bag = [0] * len(words)
    for sw in sentence_words:
        for i, word in enumerate(words):
            if word == sw:
                bag[i] = 1
    return np.array(bag)

def predict_class(sentence):
    bow_input = bow(sentence, words)
    res = model.predict(np.array([bow_input]))[0]
    ERROR_THRESHOLD = 0.25
    results = [[i, r] for i, r in enumerate(res) if r > ERROR_THRESHOLD]

    results.sort(key=lambda x: x[1], reverse=True)
    return_list = [{"intent": classes[r[0]], "probability": str(r[1])} for r in results]
    return return_list

def get_response(intents_list, intents_json):
    if len(intents_list) == 0:
        return "Sorry, I didn't understand that. Can you describe your symptoms more clearly?"

    tag = intents_list[0]["intent"]
    for intent in intents_json["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])

def chat():
    print("Hello! I'm your health assistant. Describe your symptoms (type 'quit' to stop):")
    while True:
        message = input("You: ")
        if message.lower() == "quit":
            print("Bot: Take care! Wishing you good health.")
            break

        intents_list = predict_class(message)
        response = get_response(intents_list, intents)
        print(f"Bot: {response}")

import speech_recognition as sr
import pyttsx3

# Initialize TTS engine
engine = pyttsx3.init()
engine.setProperty('rate', 160)  # Speaking speed

def speak(text):
    engine.say(text)
    engine.runAndWait()

# Initialize recognizer
recognizer = sr.Recognizer()

def voice_chat():
    print("Voice Assistant Active. Say something (say 'quit' to stop).")

    while True:
        with sr.Microphone() as source:
            print("Listening...")
            audio = recognizer.listen(source)



            try:
                query = recognizer.recognize_google(audio)
                print(f"You said: {query}")

                if query.lower() == "quit":
                    speak("Take care! Wishing you good health.")
                    break

                intents_list = predict_class(query)
                response = get_response(intents_list, intents)
                print(f"Bot: {response}")
                speak(response)

            except sr.UnknownValueError:
                print("Sorry, I didn't catch that.")
                speak("Sorry, I didn't catch that.")
            except sr.RequestError as e:
                print(f"API error: {e}")
                speak("Sorry, I'm facing technical difficulties.")

# For text mode
chat()

