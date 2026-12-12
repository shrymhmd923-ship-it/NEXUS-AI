# NEXUS AI — Intelligent Personal AI Assistant

\<p align="center">
&#x20; \<strong>A modular AI assistant powered by LLMs, Retrieval-Augmented Generation, persistent memory, tool calling, and multi-agent orchestration.\</strong>
\</p>

\<p align="center">
&#x20; \<img src="[https://img.shields.io/badge/Python-3.13-blue?logo=python](https://img.shields.io/badge/Python-3.13-blue?logo=python)" />
&#x20; \<img src="[https://img.shields.io/badge/FastAPI-7.1.0-009688?logo=fastapi](https://img.shields.io/badge/FastAPI-7.1.0-009688?logo=fastapi)" />
&#x20; \<img src="[https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker)" />
&#x20; \<img src="[https://img.shields.io/badge/LLM-Ollama-black](https://img.shields.io/badge/LLM-Ollama-black)" />
&#x20; \<img src="[https://img.shields.io/badge/Status-Active-success](https://img.shields.io/badge/Status-Active-success)" />
\</p>

---

## Overview

**NEXUS AI** is an intelligent personal AI assistant designed to combine conversational AI with practical agent capabilities.

The project brings together document intelligence, persistent conversation memory, tool execution, task planning, and multi-agent workflows in one modular application.

It also provides a REST API built with FastAPI, protected by API-key authentication and packaged for deployment using Docker.

## Key Features

- **Conversational AI:** Interact with a locally hosted language model.
- **Persistent Memory:** Store and retrieve conversation history using SQLite.
- **Document Intelligence (RAG):** Load, split, embed, and retrieve document content to support context-aware answers.
- **Tool Calling:** Execute supported tools such as calculations and text analysis.
- **Advanced Agent (V5):** Break tasks into structured execution plans and execute them through tools.
- **Multi-Agent System (V6):** Route tasks to specialized agents and collect their results.
- **FastAPI Backend (V7.1):** Expose assistant and agent capabilities through REST endpoints.
- **API Security:** Protect API endpoints using `X-API-Key` authentication.
- **Docker Deployment:** Build and run the API in a container.

## Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit Interface]
    U --> API[FastAPI Backend]

    UI --> LLM[Ollama LLM]
    UI --> MEM[SQLite Memory]
    UI --> RAG[Document RAG]

    API --> CHAT[Chat Agent]
    API --> V5[Advanced Agent V5]
    API --> V6[Multi-Agent System V6]

    CHAT --> LLM
    V5 --> PLAN[Task Planner]
    PLAN --> TOOLS[Tool Execution]
    V6 --> ROUTER[Agent Router]
    ROUTER --> SPECIAL[Specialized Agents]

    RAG --> VECTOR[Vector Database]
```

## Technology Stack

| Category       | Technologies              |
| -------------- | ------------------------- |
| Language       | Python                    |
| User Interface | Streamlit                 |
| LLM Runtime    | Ollama                    |
| LLM Framework  | LangChain                 |
| API            | FastAPI, Pydantic         |
| RAG            | Embeddings, ChromaDB      |
| Memory         | SQLite                    |
| Agents         | Custom Agent Architecture |
| Deployment     | Docker, Docker Compose    |
| Testing        | Pytest                    |

## Project Structure

```text
NEXUS-AI/
│
├── My-app.py
├── api.py
│
├── agent_engine.py
├── planner.py
├── tools.py
├── v5_engine.py
├── v6_agents.py
├── v6_engine.py
│
├── document_loader.py
├── text_splitter.py
├── embedding_manager.py
├── rag_engine.py
├── v3_interface.py
├── memory.py
│
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .gitignore
│
├── requirements-api.txt
│
└── tests/
    ├── test_agent_engine.py
    ├── test_app.py
    ├── test_embeddings.py
    ├── test_loader.py
    ├── test_memory.py
    ├── test_rag.py
    ├── test_security.py
    ├── test_splitter.py
    ├── test_tool_calling.py
    ├── test_tool_execution.py
    ├── test_v5.py
    └── test_v6.py
```

*Note: Test files are currently located in the project root.*

## API Documentation

The FastAPI backend exposes the following endpoints:

| Method | Endpoint                 | Description             | Authentication |
| ------ | ------------------------ | ----------------------- | -------------- |
| GET    | `/`                      | API information         | Not required   |
| GET    | `/health`                | Health check            | Not required   |
| POST   | `/api/v1/chat`           | Conversational AI       | API Key        |
| POST   | `/api/v1/agent/advanced` | Advanced planning agent | API Key        |
| POST   | `/api/v1/agent/multi`    | Multi-agent execution   | API Key        |

Interactive API documentation:

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

### Example Request

```json
{
  "message": "Calculate 125 multiplied by 8."
}
```

Include your API key in the request header:

```http
X-API-Key: YOUR_NEXUS_API_KEY
```

### Example Response

```json
{
  "success": true,
  "answer": "The calculation of 125 multiplied by 8 is 1000.",
  "metadata": {}
}
```

## Run with Docker

### Prerequisites

- Docker Desktop
- Ollama installed and running on the host
- The configured Ollama model available locally

The current local model configuration uses `qwen2.5:1.5b`.

### 1. Clone the Repository

```bash
git clone https://github.com/shrymhmd923-ship-it/NEXUS-AI.git
cd NEXUS-AI
```

### 2. Configure Environment Variables

Create a `.env` file in the project root:

```env
NEXUS_API_KEY=replace_with_your_own_secret_key
```

Never commit your real `.env` file or expose your API key.

### 3. Build and Start

```bash
docker compose up --build -d
```

### 4. Verify the API

Open:

```text
http://localhost:8000/health
```

Expected response:

```json
{
  "status": "healthy",
  "application": "NEXUS AI API",
  "version": "7.1.0"
}
```

### 5. View Logs

```bash
docker compose logs -f
```

## Testing

The project includes tests covering several core components:

- Agent execution
- Tool calling and tool execution
- Memory operations
- Document loading
- Text splitting
- Embeddings and retrieval
- Security checks
- V5 planning and execution
- V6 multi-agent workflows

Run the relevant tests using:

```bash
pytest
```

## Development Roadmap

- [x] Conversational AI foundation
- [x] Persistent conversation memory
- [x] Document Intelligence and RAG
- [x] Tool calling and execution
- [x] Advanced task planning (V5)
- [x] Multi-agent orchestration (V6)
- [x] FastAPI production interface (V7.1)
- [x] Docker containerization
- [x] Expanded integration and end-to-end testing
- [x] Improved documentation and visual demonstrations

## Security Notes

- API endpoints that execute assistant or agent operations require an API key.
- API keys must be stored in environment variables.
- Local databases, vector stores, model artifacts, and secrets should not be committed.
- Do not expose the API publicly without appropriate deployment security controls.

## Project Status

**NEXUS AI V7.1 — Active Development**

This repository represents the integrated assistant and API implementation. Fine-tuning experiments are not part of the current release.

## Author

**Mohamed Mohsen Mohamed Soliman**

Artificial Intelligence Student | AI Engineering

GitHub: [@shrymhmd923-ship-it](https://github.com/shrymhmd923-ship-it)

---

\<p align="center">   \<strong>Building intelligent systems, one layer at a time.\</strong> \</p>
