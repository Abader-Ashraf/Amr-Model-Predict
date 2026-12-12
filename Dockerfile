FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY amr_core.py app.py verify_model.py ./
COPY .streamlit ./.streamlit
COPY data ./data
COPY outputs ./outputs
RUN python verify_model.py
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0"]
