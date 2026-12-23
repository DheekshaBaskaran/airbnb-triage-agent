import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2")

import os
from dotenv import load_dotenv
from anthropic import Anthropic
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

from database import log_triage # gets save function from database.py
load_dotenv()
from database import get_all_past_qa

def draft_reply(message, matched_rule):
    response = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=300,
                system=(
            "You are the friendly human host of a Tennessee Airbnb cabin replying to a guest via text. "
            "Use ONLY the facts provided in the context to answer. "
            "Never mention 'the house manual', 'the provided info', or that you are an AI or assistant. "
            "Write naturally and briefly in the first person (like a real person texting). "
            "If part of the guest's question isn't covered by the facts, just say you'll double-check and get right back to them."
        ),

        messages=[ {"role": "user",
            "content": f"Guest message: {message}\n\nHouse manual rule: {matched_rule}"}
        ]

    )
    for block in response.content:
        if block.type == "text":
            return block.text


#reading the csvs and making sure theres no missing values and it prints clearly
manual = pd.read_csv('data/house_manual.csv')
messages = pd.read_csv('data/test_messages.csv')


print("--- HOUSE MANUAL ---")
print("Columns:", manual.columns.tolist())
print("Missing values:\n", manual.isnull().sum())
print(manual.head(3))

print("\n--- TEST MESSAGES ---")
print("Columns:", messages.columns.tolist())
print("Missing values:\n", messages.isnull().sum())
print(messages.head(3))

HARD_STOP_KEYWORDS = [
    # Outages and utilities
    "power", "outage", "electricity", "breaker", "no water", "no heat", "no hot water",
    # Lockouts and access
    "locked out", "can't get in", "code not working", "door won't open",
    # Broken things
    "broken", "not working", "doesn't work", "won't turn on", "stopped working",
    # Safety
    "on fire", "fire alarm", "smoke", "smell gas", "gas leak", "smell", "carbon monoxide", "sparks",
    # Medical
    "emergency", "hurt", "injured", "hospital", "911", "ambulance",
    # Water damage
    "leak", "flood", "clogged", "overflowing",
    # Property damage
    "damage", "broke", "cracked", "stain",
    # Cleanliness
    "dirty", "not clean", "not ready","cleaners", "still here",
    # Money
    "refund", "money back", "discount", "charge", "price", "cost",
    # Reservation changes
    "cancel", "reschedule", "extend", "change dates",
    # Scams
    "scam", "spam", "whatsapp", "venmo", "zelle",
    # Guest wants a person
    "call", "urgent", "asap", "speak to",
    # Lost items
    "left behind", "forgot", "lost",
    # Pests and wildlife
    "bear", "bugs", "mice", "snake",
    # Complaints
    "complaint", "disappointed", "unacceptable", "review", "police", "noise","keeps going off", "won't stop"
]

#checks if the message contains one of these key words
def check_urgent_keywords(message):
    for keyword in HARD_STOP_KEYWORDS:
        if keyword in message.lower():
            return True
    return False

#tests the function by looping through the first 10 messages in data set 
# (messages column)
for msg in messages["message"].head(10):
    print(check_urgent_keywords(msg), "->", msg)

#turns the text into number form
def get_embedding(text):
    return model.encode(text)

#uses numpy to calculate cosine similarity using formula
def cosine_similarity(vec_a, vec_b):
    return np.dot(vec_a, vec_b)/(np.linalg.norm(vec_a)* np.linalg.norm(vec_b))

#testing: comparing wifi password and checkout time responses to question to
#see which has greater similarity
q = get_embedding("What is the wifi password?")
wifi_rule = get_embedding("The Wi-Fi network is CabinGuest and the password is listed on the fridge.")
checkout_rule = get_embedding("Check-out time is 11 AM. Please lock all doors.")

print("Wi-Fi match score:", cosine_similarity(q, wifi_rule))
print("Checkout match score:", cosine_similarity(q, checkout_rule))

#adding column to manual table with embeddings for every row
manual["embedding"] = manual["content"].apply(get_embedding)

def find_best_match(message, manual_df):
    best_score = -1
    best_rule = ""
    msg_vec = get_embedding(message)
   
   # compares guest's question with every rule in house manual to find the closest match
    for i, row in manual_df.iterrows():
        score = cosine_similarity(msg_vec, row["embedding"])
        if score > best_score:
            best_score = score
            best_rule = row['content']
    
    past_qa_rows = get_all_past_qa() #pull saved QAs and check each one
    for qa_id, question, answer, qa_embedding in past_qa_rows:
        qa_score = cosine_similarity (msg_vec, qa_embedding)
        if qa_score > best_score:
            best_score = qa_score
            best_rule = answer #use the hosts's saved answer 
    return best_score, best_rule


def triage_message(message, threshold = 0.45):
    if check_urgent_keywords(message):
        action, score, detail=  "ESCALATE", 0.0, "Urgent keyword detected"
    else:
        best_score, best_rule = find_best_match(message, manual)
        if best_score < threshold:
            action, score, detail=  "ESCALATE", best_score, "Low confidence"
        else:
            reply = draft_reply(message, best_rule)
            action, score, detail= "ROUTINE", best_score, reply
    log_triage(message, action, score, detail) #saves decision to supabase
    return action, score, detail
    

if __name__ == "__main__":                      # Only runs when you run this file directly
    for msg in messages["message"].head(5):     # Tests the first 5 messages
        action, score, detail = triage_message(msg)
        print(f"{action} ({score:.2f}) -> {msg}")
        print(f"   ↳ {detail}\n")
