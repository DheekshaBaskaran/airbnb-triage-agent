from fastapi import FastAPI, BackgroundTasks, HTTPException #lets us run slow work after replying 200 OK bc ownerrez has 4 sec timeout for server to reply                 # Imports the web framework
from pydantic import BaseModel    # Validates incoming JSON data automatically
from database import get_recent_logs, save_past_qa 
from triage_engine import triage_message, get_embedding  
from typing import Optional
import secrets
import os

app = FastAPI(title = "Airbnb Triage Agent") #creates web server app

class MessageRequest(BaseModel):
    message: str        #defines the shape of the json data a user must send to /triage
    thread_id: Optional[str] = None #defaults to none if caller doesnt send one
    property_id: str = "ember_den"  # Defaults to ember_den if not provided

class QARequest(BaseModel):
    question: str  # Must be a text string
    answer: str 
    property_id: str = "ember_den"    

# POST endpoint because we are sending new data to save in the database
@app.post("/qa")
def add_past_qa(request: QARequest):
    embedding = get_embedding(request.question) #turn guest's q into embedding vector
    save_past_qa(request.question, request.answer, embedding, property_id=request.property_id) #save to database; pass property id so the saved answer corresponds to that property
    return {"status": "saved", "question": request.question}

#GET / checks if server is alive
@app.get("/")
def health_check():
    return {"status": "ok"}

#POST /triage accepts guest message, runs engine and returns JSON (returns the score, response, action)
#Streamlit sends both the message and the thread_id to FastAPI
@app.post("/triage")
def run_triage(req: MessageRequest):
    action, score, detail = triage_message(req.message, thread_id = req.thread_id, property_id=req.property_id)
    return{
        "action":action,
        "similarity_score": round(float(score),4),
        "detail": detail
    }

#GET /logs gets the latest triage decisions from supabase
@app.get("/logs")
def fetch_logs(limit: int = 10):
    rows = get_recent_logs(limit)
    return {"logs": rows}

# Translates OwnerRez's  property IDs into readable cabin names
PROPERTY_MAP = {
    "473443": "ember_den"
}
#runs in background AFTER we reply 200 OK to ownerrez
PROPERTY_MAP = {
    "473443": "ember_den"
}

def process_ownerrez_webhook(payload: dict):
    print("Received OwnerRez webhook:", payload)

    # 1. Unwrap "entity" if present (fallback to payload for simple curl tests)
    if "entity" in payload:
        data = payload["entity"]
    else:
        data = payload

    # 2. Skip outgoing host replies and unsent drafts
    from_role = data.get("from_role")
    if from_role is not None and from_role != "guest":
        print("Skipping non-guest message from:", from_role)
        return

    if data.get("is_draft") == True:
        print("Skipping draft message.")
        return

    # 3. Grab the nested "thread" dictionary where OwnerRez stores thread_id and property_id
    thread_info = data.get("thread")
    if thread_info is None:
        thread_info = {}

    guest_msg = data.get("body")

    # Look inside "thread" first, then fall back to top-level for curl tests
    raw_thread_id = thread_info.get("id")
    if raw_thread_id is None:
        raw_thread_id = data.get("thread_id")

    raw_property_id = thread_info.get("property_id")
    if raw_property_id is None:
        raw_property_id = data.get("property_id")

    # 4. Convert thread_id to text
    if raw_thread_id is not None:
        thread_id = str(raw_thread_id)
    else:
        thread_id = None

    # 5. Translate property_id using PROPERTY_MAP (473443 -> "ember_den")
    if raw_property_id is not None:
        raw_prop_str = str(raw_property_id)
        if raw_prop_str in PROPERTY_MAP:
            property_id = PROPERTY_MAP[raw_prop_str]
        else:
            property_id = raw_prop_str
    else:
        property_id = "ember_den"

    # 6. Run triage only if there is an actual message
    if guest_msg:
        triage_message(guest_msg, thread_id=thread_id, property_id=property_id)


#url that ownerrez will send POST requests to
# {secret} grabs whatever token is at the end of the URL
@app.post("/webhook/ownerrez/{secret}")
def ownerrez_webook(secret: str, payload:dict, background_tasks: BackgroundTasks): #automatically gets username and password from request

    expected_secret = os.getenv("WEBHOOK_SECRET", "")

    # Reject if the secret isn't set or doesn't match what's in the URL
    if not expected_secret or not secrets.compare_digest(secret, expected_secret):
        raise HTTPException(status_code=401, detail="Unauthorized")

 # If the password matched, run triage in the background and reply immediately
    background_tasks.add_task(process_ownerrez_webhook, payload) #queue slower ai+ supabase work to run in background

    return {"status": "recieved"} #reply w this immedietly
