from fastapi import FastAPI                  # Imports the web framework
from pydantic import BaseModel               # Validates incoming JSON data automatically
from triage_engine import triage_message     
from database import get_recent_logs  

app = FastAPI(title = "Airbnb Triage Agent") #creates web server app

class MessageRequest(BaseModel):
    message: str        #defines the shape of the json data a user must send to /triage

#GET / checks if server is alive
@app.get("/")
def health_check():
    return {"status": "ok"}

#POST /triage accepts guest message, runs engine and returns JSON (returns the score, response, action)
@app.post("/triage")
def run_triage(req: MessageRequest):
    action, score, detail = triage_message(req.message)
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