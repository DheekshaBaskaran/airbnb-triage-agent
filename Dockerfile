# Start with a clean, mini computer that already has Python 3.11 installed
FROM python:3.11-slim

# Create a main folder called "app" to keep all our files inside
WORKDIR /app

# Tell the AI model to save its downloaded files in a temporary folder so it doesn't get blocked
ENV HF_HOME=/tmp/huggingface

# Copy our list of Python libraries into the "app" folder
COPY requirements.txt .

# Install every library from that list
RUN pip install --no-cache-dir -r requirements.txt

# Copy our code folder (api.py, triage_engine.py, database.py) into the "app" folder
COPY src/ ./src/

# Open door #7860 (Hugging Face always sends web traffic through this exact door)
EXPOSE 7860

# Turn on the FastAPI server so outside websites (like OwnerRez) can reach it
CMD ["uvicorn", "api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "7860"]
