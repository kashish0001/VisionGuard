import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from dotenv import load_dotenv

# load .env explicitly
load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

# FAIL FAST (important for debugging)
if not DATABASE_URL:
    raise Exception("DATABASE_URL not found in environment variables")

# IMPORTANT: force IPv4 (fixes Windows localhost issue)
DATABASE_URL = DATABASE_URL.replace("localhost", "127.0.0.1")

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()