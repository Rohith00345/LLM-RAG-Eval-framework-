FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PYTHONPATH=src:tests

# Default: run the offline evaluation suite (UI tests excluded; no browsers in image)
CMD ["pytest", "-m", "not ui", "-n", "auto", "--html=reports/report.html", "--self-contained-html"]
