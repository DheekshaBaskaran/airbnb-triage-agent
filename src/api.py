from fastapi import FastAPI                  # Imports the web framework
from pydantic import BaseModel               # Validates incoming JSON data automatically
from database import get_recent_logs, save_past_qa 
from triage_engine import triage_message, get_embedding  


app = FastAPI(title = "Airbnb Triage Agent") #creates web server app

class MessageRequest(BaseModel):
    message: str        #defines the shape of the json data a user must send to /triage

class QARequest(BaseModel):
    question: str  # Must be a text string
    answer: str    

# POST endpoint because we are sending new data to save in the database
@app.post("/qa")
def add_past_qa(request: QARequest):
    embedding = get_embedding(request.question) #turn guest's q into embedding vector
    save_past_qa(request.question, request.answer, embedding) #save to database
    return {"status": "saved", "question": request.question}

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