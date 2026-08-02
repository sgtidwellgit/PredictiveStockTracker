"""
Regenerate db/schema.sql's CREATE TABLE statements from the current
SQLAlchemy models. Requires no live database connection — it compiles DDL
against the PostgreSQL dialect directly.

Usage:
    python scripts/dump_schema.py

Prints CREATE TABLE statements for every model to stdout. The view
definition (v_daily_analysis) and descriptive comments in db/schema.sql are
maintained by hand — this script only regenerates the table DDL, which you
can diff against db/schema.sql after a model change.
"""
import sys
import io
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from sqlalchemy.schema import CreateTable
from sqlalchemy.dialects import postgresql

from app.database import Base
import app.models  # noqa: F401  (registers all model classes on Base.metadata)

dialect = postgresql.dialect()
tables = sorted(Base.metadata.tables.values(), key=lambda t: t.name)

print(f"-- Generated from SQLAlchemy models -- {len(tables)} tables\n")
for table in tables:
    ddl = str(CreateTable(table).compile(dialect=dialect)).strip()
    print(f"-- Table: {table.name}\n{ddl};\n")
