import streamlit as st #for interactive web app (buttons, etc)
import requests #sends http requests (POST, GET) to fastapi backend
import pandas as pd

API_URL = "http://127.0.0.1:8000"

st.title("Airbnb Guest Triage Agent") #page heading

tab1, tab2 = st.tabs(['Live Tester', 'Ops Dashboard']) #2 clickable tabs

#tab1 (live tester)

with tab1: 
    msg = st.text_area("Enter a gurst message:", placeholder='e.g. What is the wifi password?')

    if st.button("Run Triage"): #when the button is clicked, checks if box not empty
        if msg.strip():
            #sends message as json to POST /triage endpoint
            res = requests.post(f'{API_URL}/triage', json={"message":msg}) 
            data = res.json() #converts JSON response to dictionary in python

            # Show a red alert for ESCALATE or a green box for ROUTINE
            if data["action"] == "ESCALATE":
                st.error(f"ACTION: {data['action']} (Score: {data['similarity_score']})")
            else:
                st.success(f"ACTION: {data['action']} (Score: {data['similarity_score']})")

            st.write("**Response / Reason:**")
            st.write(data["detail"])

#tab2 ops dashboard
with tab2:
    if st.button("Refresh Logs"): #when refresh logs clicked, gets 20 newest saved decisions from supabase
        res = requests.get(f"{API_URL}/logs?limit=20")
        rows = res.json()["logs"]

#turns the rows into a labled table and displays
        df = pd.DataFrame(rows, columns=["ID", "Guest Message", "Action", "Score", "Detail", "Timestamp"])
        st.dataframe(df, use_container_width=True)