import sys
import os
# Ensure the current directory is in the Python path and takes precedence
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI
from routes import diagnosis
from database import engine, Base

app = FastAPI(title="Brain Clot Detection API")

app = FastAPI()

def read_root():
    return {"message": "Welcome to the Diagnosis API"}



# Create tables
Base.metadata.create_all(bind=engine)

# Include Routes
app.include_router(diagnosis.router)
