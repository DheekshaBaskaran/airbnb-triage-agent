import streamlit as st #for interactive web app (buttons, etc)
import requests #sends http requests (POST, GET) to fastapi backend
import pandas as pd

API_URL = "https://airbnb-triage-agent-production.up.railway.app" # Points Streamlit to  24/7 live FastAPI server on Railway

st.title("Airbnb Guest Triage Agent") #page heading

tab1, tab2 = st.tabs(['Live Tester', 'Ops Dashboard']) #2 clickable tabs

#tab1 (live tester)

with tab1: 
    property_id = st.selectbox("Select Property:", ["ember_den", "other_cabin"])
    thread_id = st.text_input("Guest/Thread ID (Optional):", placeholder="e.g. guest_sarah") #textbox to group messages from same guest
    msg = st.text_area("Enter a guest message:", placeholder='e.g. What is the wifi password?')

    if st.button("Run Triage"): #when the button is clicked, checks if box not empty
        if msg.strip():
            if thread_id.strip():
                clean_thread_id = thread_id.strip() # Turn a blank input box into None so we don't save empty strings as a thread_id
            else:
                clean_thread_id = None

            #sends message adn thread_id as json to POST /triage endpoint
            res = requests.post(f'{API_URL}/triage', json={"message":msg, "thread_id": clean_thread_id, "property_id": property_id}) 
            data = res.json() #converts JSON response to dictionary in python

            # Show a red alert for ESCALATE or a green box for ROUTINE
            if data["action"] == "ESCALATE":
                st.error(f"ACTION: {data['action']} (Score: {data['similarity_score']})")
                st.session_state["last_escalated"] = msg  # Save the question so the form appears
            else:
                st.success(f"ACTION: {data['action']} (Score: {data['similarity_score']})")
                st.session_state["last_escalated"] = None  # Hide the form if it's ROUTINE

            st.write("**Response / Reason:**")
            st.write(data["detail"])
   
   # Checks Streamlit's temporary memory to see if the last message escalated; if so, shows the form to save your answer to Supabase
    if st.session_state.get("last_escalated"):
            st.divider()  # Adds horizontal line
            st.subheader("Teach the Agent (Save Host Answer)")
            st.write(f"**Guest asked:** {st.session_state['last_escalated']}")
            
            host_answer = st.text_area("Your approved answer:")
            
            if st.button("Save Host Answer"):
                if host_answer.strip():
                    # Send the question and your answer to your new POST /qa endpoint
                    qa_res = requests.post(
                        f"{API_URL}/qa",
                        json={
                            "question": st.session_state["last_escalated"],
                            "answer": host_answer,
                            "property_id": property_id  # new host answers saved under selected property
                        }
                    )
                    if qa_res.status_code == 200:
                        st.success("Saved! Try running that same question again.")
                        st.session_state["last_escalated"] = None  # Hide the form after saving

#tab2 ops dashboard
with tab2:
    if st.button("Refresh Logs"): #when refresh logs clicked, gets 20 newest saved decisions from supabase
        res = requests.get(f"{API_URL}/logs?limit=20")
        rows = res.json()["logs"]

#turns the rows into a labled table and displays
        df = pd.DataFrame(rows, columns=["ID", "Guest Message", "Action", "Score", "Detail", "Timestamp", "Thread ID","Property ID"])
        st.dataframe(df, use_container_width=True)