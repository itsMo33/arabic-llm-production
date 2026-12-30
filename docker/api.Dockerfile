FROM python:3.12-slim
WORKDIR /app
COPY docker/api-requirements.txt .
RUN pip install --no-cache-dir -r api-requirements.txt
COPY src/arabic_llm ./arabic_llm
COPY service ./service
RUN useradd --no-create-home app
USER app
EXPOSE 8080
CMD ["uvicorn", "service.main:app", "--host", "0.0.0.0", "--port", "8080", "--no-access-log"]
