FROM python:3.11-slim

WORKDIR /app

COPY model.joblib .
COPY app.py .

RUN pip install fastapi uvicorn numpy scikit-learn joblib

EXPOSE 8001

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001"]