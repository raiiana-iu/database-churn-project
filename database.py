import os
from sqlalchemy import create_engine

# Read the database connection URL
DATABASE_URL = os.environ["DATABASE_URL"]
# Create the PostgreSQL database engine
engine = create_engine(DATABASE_URL)