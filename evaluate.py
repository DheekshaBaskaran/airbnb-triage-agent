import sys
sys.path.append("src") #allows python to import files from src folder
import pandas as pd
from triage_engine import check_urgent_keywords, find_best_match, manual, client

df = pd.read_csv("data/test_messages.csv")

#Runs only  guardrails
def predict_guarded(message, threshold = 0.45):
    if check_urgent_keywords(message): #guardrail 1: checks urgent keyword
        return "ESCALATE"
    score, _ = find_best_match(message, manual) 
    #just gives the score, ignores the best rule
    #(just testing whether routine or escalate returned)

    if score<threshold: #guardrail 2: is similarity between msg and manual <0.45
        return "ESCALATE"
    return "ROUTINE"


#unguarded baseline(what im comparing against)
#asks Claude to guess with NO keywords and NO house manual

def predict_baseline(message):
    response = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=50,                          # we only want 1 word back
        system=(
            "Classify this Airbnb guest message as ROUTINE or ESCALATE. "
            "Reply with ONLY one word: ROUTINE or ESCALATE."
        ),
        messages=[{"role": "user", "content": message}]
    )
    for block in response.content:
        if block.type =="text": #loops through blocks and makes sure its not a thinking block
            return "ESCALATE" if "ESCALATE" in block.text.upper() else "ROUTINE"
    return "ESCALATE" #if no text block


def score_predictions(y_true, y_pred, name):
    correct = sum(t==p for t, p in zip(y_true, y_pred)) #zip pairs the true label with predcited label side by side
    #sum counts how many pairs match exactly
    accuracy = (correct/len(y_true))*100

    #escalation recall = emergencies caught/total real emergencies
    actual_escalates = sum(t=="ESCALATE" for t in y_true)
    caught_escalates = sum(t=="ESCALATE" and p == "ESCALATE" for t, p in zip(y_true, y_pred))
    if actual_escalates > 0:
        recall = (caught_escalates / actual_escalates) * 100
    else: 
       recall = 0
    print(f"\n--- {name} ---")
    print(f"Overall Accuracy:  {accuracy:.1f}% ({correct}/{len(y_true)})")
    print(f"Escalation Recall: {recall:.1f}% ({caught_escalates}/{actual_escalates} emergencies caught)")


# Cleans up CSV's expected_action column (array of the true action)
y_true = df["expected_action"].str.strip().str.upper().tolist()

# Runs both models on every message (predictions from both)
guarded_preds = [predict_guarded(m) for m in df["message"]] 
baseline_preds = [predict_baseline(m) for m in df["message"]]

# Prints the final scores
score_predictions(y_true, baseline_preds, "Unguarded LLM Baseline")
score_predictions(y_true, guarded_preds, "Guarded Triage Engine (Ours)")

print("\n--- MISTAKES TO INSPECT ---")

# Loops through the message, true label (t), and your engine's guess (p) together
for msg, t, p in zip(df["message"], y_true, guarded_preds):
    if t != p:                                       # Only look at messages we got wrong
        hit_keyword = check_urgent_keywords(msg)     # Check if a keyword triggered it
        score, _ = find_best_match(msg, manual)      # Check the cosine similarity score

        if t == "ESCALATE" and p == "ROUTINE":
            print(f"[MISSED EMERGENCY] (score={score:.2f}) -> {msg}")
        else:
            reason = "KEYWORD" if hit_keyword else f"LOW SCORE ({score:.2f})"
            print(f"[FALSE ALARM - {reason}] -> {msg}")
