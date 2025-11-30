#!/bin/sh
# Simple script to run the FastAPI backend (development)
export PYTHONPATH="$(pwd)/app"
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
