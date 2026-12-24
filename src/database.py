import os
import psycopg2
from dotenv import load_dotenv

load_dotenv()

def get_connection():
    return psycopg2.connect(os.getenv("DATABASE_URL"))

#makes a table if it doesn't already exists, automatically gives every row a unique id
#text = any string (guest message or 'routine')
#double precision[] list of decimals for 384 number embedding vector 
#timestamps stamps exact date/time when row is added
def init_db():
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS house_manual (
            id SERIAL PRIMARY KEY,
            category TEXT,
            content TEXT,
            embedding DOUBLE PRECISION[]
    
        );
    """)
# Create the past_qa table 
    cur.execute("""
        CREATE TABLE IF NOT EXISTS past_qa (
            id SERIAL PRIMARY KEY,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            embedding DOUBLE PRECISION[],
       
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
   #thread id groups messages from same guest
    cur.execute("""
        CREATE TABLE IF NOT EXISTS triage_logs (
            id SERIAL PRIMARY KEY,
            thread_id TEXT,                                     
            guest_message TEXT,
            action TEXT,
            similarity_score DOUBLE PRECISION,
            detail TEXT,
      
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
#adds column to pre existing table
    cur.execute("""ALTER TABLE triage_logs ADD COLUMN IF NOT EXISTS thread_id TEXT; """)
    cur.execute("ALTER TABLE house_manual ADD COLUMN IF NOT EXISTS property_id TEXT;")
    cur.execute("ALTER TABLE past_qa ADD COLUMN IF NOT EXISTS property_id TEXT;")
    cur.execute("ALTER TABLE triage_logs ADD COLUMN IF NOT EXISTS property_id TEXT;")

    conn.commit()
    cur.close()
    conn.close()
 # INSERT INTO  adds a new row; %s are  placeholders for  4 values
def log_triage(guest_message, action, score, detail, thread_id=None, property_id=None): #thread id optional
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO triage_logs (guest_message, action, similarity_score, detail, thread_id, property_id)
        VALUES (%s, %s, %s, %s, %s, %s);
        """,
        (guest_message, action, float(score), detail, thread_id, property_id)  # Fills the 4 %s spots
    )
    conn.commit() #presses save so postgres keeps the new row
    cur.close()
    conn.close()  
# closes messsger and connection

#reads the rows (no commit needed since we're just reading)
# select * grabs all columns, sorts by descending so newest rows at the top 
#stops after 10 rows (limit)
def get_recent_logs(limit=10):
    conn = get_connection()
    cur = conn.cursor() 
    cur.execute(
        "SELECT * FROM triage_logs ORDER BY created_at DESC LIMIT %s;",
        (limit,)                       
    )


    rows = cur.fetchall() #gets results and stores in python list
    cur.close()
    conn.close()
    return rows

def get_thread_history(thread_id, limit=5):
    conn = get_connection()
    cur = conn.cursor()
# Gets the last 'limit' ROUTINE message + reply pairs for ONE specific guest thread, in chronological order
#Detail = what we responded with

    cur.execute(
        """ SELECT guest_message, detail
        FROM triage_logs
        WHERE thread_id = %s AND action = 'ROUTINE'
        ORDER BY created_at DESC
        LIMIT %s;
        """,
        (thread_id, limit)
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()
#reads from oldest to newest
    rows.reverse()
    return rows

def save_past_qa(question, answer, embedding, property_id=None):
    conn = get_connection()
    cur = conn.cursor()
    clean_embedding = []
    for i in embedding:
        clean_embedding.append(float(i)) #convert each numpy float to a standard Python float
    
    cur.execute(
        """INSERT INTO past_qa(question, answer, embedding, property_id)
        VALUES(%s, %s, %s, %s);
        """,
        (question, answer, clean_embedding, property_id) #fills placeholders
    )

    conn.commit()  # Saves the new row to Supabase
    cur.close()
    conn.close()

def get_all_past_qa(property_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, question, answer, embedding FROM past_qa WHERE property_id = %s;",(property_id,)) #get the 4 columns we need
    rows = cur.fetchall()

    cur.close()
    conn.close()
    return rows

def get_house_manual(property_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, category, content, embedding FROM house_manual WHERE property_id = %s;",(property_id,)) #gets 4 columns 
    rows = cur.fetchall() # Returns a list of (id, category, content, embedding)
    cur.close()
    conn.close()
    return rows

def fill_manual_embeddings():
    from triage_engine import get_embedding
    conn = get_connection()
    cur = conn.cursor()
    
    #gets every row that doesn't have an embedding yet
    cur.execute("SELECT id, content FROM house_manual WHERE embedding IS NULL")
    rows = cur.fetchall()

    #finds vector for each row and save it back with update
    for row_id, content in rows:
        vec = get_embedding(content).tolist()
        cur.execute(
            "UPDATE house_manual SET embedding = %s WHERE id = %s;", (vec,row_id)
        )#UPDATE finds each existing row by its id and fills in  blank embedding slot.
    conn.commit()
    cur.close()
    conn.close()
    print(f"Updated {len(rows)} rows with embeddings")


if __name__ == "__main__":               # Only runs when you run this file directly
    init_db()                            # Makes sure the tables exist
    fill_manual_embeddings()
  


