FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY docqa ./docqa
RUN pip install --no-cache-dir .
COPY demo_docs ./demo_docs
EXPOSE 8000
# pass the key at run time:  docker run --env-file .env -p 8000:8000 grounded-docqa
CMD ["uvicorn", "docqa.api:app", "--host", "0.0.0.0", "--port", "8000"]
