# models.py
from sqlalchemy import Column, Integer, String, DateTime, JSON
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.ext.declarative import declarative_base
import uuid

Base = declarative_base()

class Diagnosis(Base):
    __tablename__ = "diagnosis"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    patient_name = Column(String, index=True)
    usecase = Column(String)
    type_of_scan = Column(String)
    input_image = Column(String)
    output_image = Column(JSON)
    status = Column(String, default="completed")
    timestamp = Column(DateTime)
    otherinfo = Column(JSON)


	