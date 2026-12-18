FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt
COPY dataset_qa ./dataset_qa
COPY validate_dataset.py ./
RUN useradd --create-home app
USER app
ENTRYPOINT ["python", "validate_dataset.py"]
CMD ["/data/dataset.yaml"]
