"""HTTP API over the trained model, and the demo frontend in web/.

    uvicorn api.main:app --reload       then open http://127.0.0.1:8000

service.py holds everything the API computes. main.py is only routing.
"""
