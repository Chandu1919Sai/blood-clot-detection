# init_db.py
from database import Base, engine
import os

def init_db():
    # Ensure the models are imported to register the tables
    from models import Diagnosis  # Import the Diagnosis model
    Base.metadata.create_all(bind=engine)
    print("Database tables created successfully!")

if __name__ == "__main__":
    init_db()