import pandas as pd
import numpy as np
import requests #sends http requests to callmebot api
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2")

import os
from dotenv import load_dotenv
load_dotenv()
from anthropic import Anthropic
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

# gets save function from database.py

from database import log_triage, get_all_past_qa, get_thread_history, get_house_manual 

def draft_reply(message, matched_rule, history=None):
    chat_messages=[]

    if history is not None: #if theres chat history add each back and forth in order
        for past_guest_msg, past_host_reply in history:
            chat_messages.append({"role": "user", "content": past_guest_msg})
            chat_messages.append({"role": "assistant", "content": past_host_reply}) #assistant = host
   
   #adds brand new guest message + matched rule at end
    chat_messages.append({"role": "user",
    "content": f"Guest message: {message}\n\nHouse manual rule: {matched_rule}" })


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

       messages = chat_messages #pass full list (past turns and new message) to claude

    )
    for block in response.content:
        if block.type == "text":
            return block.text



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

NO_ACTION_PHRASES = [
    "thank you", "thanks", "thanks!", "thx", "ty",
    "ok", "okay", "got it", "sounds good", "perfect", "great", "awesome"
]

#checks if the message contains one of these key words
def check_urgent_keywords(message):
    for keyword in HARD_STOP_KEYWORDS:
        if keyword in message.lower():
            return True
    return False

#turns the text into number form
def get_embedding(text):
    return model.encode(text)

def is_pleasantry(message):
    # Clean up message
    clean_msg = message.strip().lower().rstrip(".! ")
    for phrase in NO_ACTION_PHRASES:
        if clean_msg == phrase:
            return True
    return False

#uses numpy to calculate cosine similarity using formula
def cosine_similarity(vec_a, vec_b):
    return np.dot(vec_a, vec_b)/(np.linalg.norm(vec_a)* np.linalg.norm(vec_b))


def find_best_match(message, property_id="ember_den"):
    best_score = -1
    best_rule = ""
    msg_vec = get_embedding(message)
   
   # compares guest's question with every rule in house manual to find the closest match
   #pulls house manual rows from supabase
    manual_rows = get_house_manual(property_id)
    for rule_id, category, content, rule_embedding in manual_rows:
        score = cosine_similarity(msg_vec, rule_embedding)
        if score > best_score:
            best_score = score
            best_rule = content
    
    past_qa_rows = get_all_past_qa(property_id) #pull saved QAs and check each one
    for qa_id, question, answer, qa_embedding in past_qa_rows:
        qa_score = cosine_similarity (msg_vec, qa_embedding)
        if qa_score > best_score:
            best_score = qa_score
            best_rule = answer #use the hosts's saved answer 
    return best_score, best_rule

def send_whatsapp_alert(message, reason, property_id='ember_den'):

    phone = os.getenv("CALLMEBOT_PHONE") #read phone num and api key from env
    api_key = os.getenv("CALLMEBOT_API_KEY")

    if not phone or not api_key: #if either missing, skip whatsapp alter
        print("Skipping WhatsApp alert: CallMeBot credentials not set.")
        return
    # Format alert text that will show up on phone
    alert_text = (
        f"🚨 ESCALATION ({property_id})\n"
        f"Reason: {reason}\n"
        f"Guest message: {message}"
    )
    url = "https://api.callmebot.com/whatsapp.php"#callmebot api url and query parameters
    params = {
        "phone": phone,
        "text": alert_text,
        "apikey": api_key
    }
     # try/except makes sure network issues doesn't crash triage
    try:
        res = requests.get(url, params=params, timeout=10)
        if res.status_code == 200:
            print("WhatsApp alert sent!")
        else:
            print("WhatsApp alert failed:", res.status_code, res.text)
    except Exception as e:
        print("Error sending WhatsApp alert:", e)


def triage_message(message, threshold = 0.45, thread_id = None, property_id="ember_den"):
    if check_urgent_keywords(message):
        action, score, detail=  "ESCALATE", 0.0, "Urgent keyword detected"
   
    elif is_pleasantry(message):
        action, score, detail = "IGNORE", 1.0, "No reply needed (pleasantry)"

    else:
        best_score, best_rule = find_best_match(message, property_id=property_id)
        if best_score < threshold:
            action, score, detail=  "ESCALATE", best_score, "Low confidence"
        else:
            history = None #only look up past chat history if thread id provided
            if thread_id is not None:
                history = get_thread_history(thread_id)

            reply = draft_reply(message, best_rule, history = history) #pass history to claude
            action, score, detail= "ROUTINE", best_score, reply
    log_triage(message, action, score, detail, thread_id = thread_id, property_id=property_id) #saves decision to supabase; thread id: saves which guest sent message

    if action == "ESCALATE":
        send_whatsapp_alert(message, detail, property_id = property_id) #detail = reason for escalation

    return action, score, detail
    

if __name__ == "__main__":                      # Only runs when you run this file directly
    messages = pd.read_csv('data/test_messages.csv')
    for msg in messages["message"].head(5):     # Tests the first 5 messages
        action, score, detail = triage_message(msg)
        print(f"{action} ({score:.2f}) -> {msg}")
        print(f"   ↳ {detail}\n")
