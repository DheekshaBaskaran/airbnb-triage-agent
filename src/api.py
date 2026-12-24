from fastapi import FastAPI, BackgroundTasks, Depends, HTTPException #lets us run slow work after replying 200 OK bc ownerrez has 4 sec timeout for server to reply                 # Imports the web framework
from pydantic import BaseModel    # Validates incoming JSON data automatically
from database import get_recent_logs, save_past_qa 
from triage_engine import triage_message, get_embedding  
from typing import Optional
import secrets
import os
from fastapi.security import HTTPBasic, HTTPBasicCredentials

app = FastAPI(title = "Airbnb Triage Agent") #creates web server app
security = HTTPBasic() #tells fastapi to espect basic auth username and password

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

#runs in background AFTER we reply 200 OK to ownerrez
def process_ownerrez_webhook(payload: dict):
    print("recieved ownerrez webhook:", payload) #lets us see JSON ownerrez sends

    guest_msg = payload.get('body') #look for guest message and thread id in JSON
    thread_id = payload.get("thread_id")

    if guest_msg:
        triage_message(guest_msg, thread_id = thread_id) #only run triage if webhook included message

#url that ownerrez will send POST requests to
@app.post("/webhook/ownerrez")
def ownerrez_webook(payload:dict, background_tasks: BackgroundTasks, credentials: HTTPBasicCredentials = Depends(security)): #automatically gets username and password from request

    expected_user = os.getenv("OWNERREZ_WEBHOOK_USER", "") #reads username and password from env
    expected_pass = os.getenv("OWNERREZ_WEBHOOK_PASS", "")

    user_ok = secrets.compare_digest(credentials.username, expected_user) #checks if strings match
    pass_ok = secrets.compare_digest(credentials.password, expected_pass)

    # Reject request if username or password is wrong
    if not user_ok or not pass_ok:
        raise HTTPException(status_code=401, detail="Unauthorized")

 # If the password matched, run triage in the background and reply immediately
    background_tasks.add_task(process_ownerrez_webhook, payload) #queue slower ai+ supabase work to run in background

    return {"status": "recieved"} #reply w this immedietly
