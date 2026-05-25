FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl && \
    rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Build FAISS index from data/pdfs (PDFs must be present at build time)
# Comment this out and run manually if you want to build index separately:
# RUN python ingest/build_index.py

EXPOSE 8000 8001 8501

# Start all three services: MCP server + FastAPI + Streamlit
CMD ["sh", "-c", "\
    uvicorn app.mcp.server:mcp_app --host 0.0.0.0 --port 8001 & \
    uvicorn app.main:app --host 0.0.0.0 --port 8000 & \
    streamlit run ui/app.py --server.port 8501 --server.address 0.0.0.0 \
"]
