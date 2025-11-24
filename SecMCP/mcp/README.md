# MCP Module

Implementation of SecMCP's **Model Context Protocol (MCP)** client–server architecture.

## File Structure

- `server.py` – MCP database server  
- `client.py` – MCP client library  
- `test_client.py` – Client test script  
- `start_server.sh` – Server startup script  
- `requirements.txt` – Dependency file  

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the Server

# Using the startup script
chmod +x start_server.sh
./start_server.sh

# Or run directly
python server.py --host 0.0.0.0 --port 8000

### 3. Test the Client
python test_client.py --server http://localhost:8000

### 4. Use in code
from task_tracker.mcp.client import configure_mcp_client

# Configure the client
client = configure_mcp_client("http://server:8000")

# Build an index
client.build_index("/path/to/docs.json", "/path/to/model", "my_index")

# Search
results = client.search(query_embedding, k=3, index_name="my_index")
