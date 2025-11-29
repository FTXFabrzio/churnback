import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from models import Cliente, PrediccionResponse
from service import predecir_baja

load_dotenv()

app = FastAPI(title="AndesTel Churn API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PrediccionResponse)
def predict(cliente: Cliente):
    return predecir_baja(cliente)
