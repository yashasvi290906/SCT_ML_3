from fastapi import FastAPI

app = FastAPI(title="PetInsight AI API")

@app.get("/")
def root():
    return {
        "message": "PetInsight AI Backend is Running"
    }