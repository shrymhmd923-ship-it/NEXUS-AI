

import os
import logging
import secrets
import time
import uuid
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, AIMessage

from agent_engine import run_nexus_agent
from v5_engine import run_v5_agent
from v6_engine import run_v6_agent


# =====================================================
# CONFIGURATION
# =====================================================

load_dotenv()

APP_NAME = "NEXUS AI API"
APP_VERSION = "7.1.0"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger("nexus_api")


# =====================================================
# FASTAPI APPLICATION
# =====================================================

app = FastAPI(
    title=APP_NAME,
    description="Production API for NEXUS AI agents.",
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc"
)


# =====================================================
# REQUEST / RESPONSE SCHEMAS
# =====================================================

class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=10000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)
    history: list[ChatMessage] = Field(
        default_factory=list,
        max_length=30
    )


class AgentRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)


class AgentResponse(BaseModel):
    success: bool
    answer: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str
    application: str
    version: str


# =====================================================
# API KEY SECURITY
# =====================================================

def verify_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key")
):
    expected_key = os.getenv("NEXUS_API_KEY")

    if not expected_key:
        raise HTTPException(
            status_code=503,
            detail="API security is not configured. Set NEXUS_API_KEY."
        )

    if not x_api_key or not secrets.compare_digest(
        x_api_key,
        expected_key
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key."
        )

    return True


# =====================================================
# REQUEST LOGGING MIDDLEWARE
# =====================================================

@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id

    start_time = time.perf_counter()

    try:
        response = await call_next(request)

        duration = time.perf_counter() - start_time

        logger.info(
            "request_id=%s method=%s path=%s status=%s duration=%.3fs",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            duration
        )

        response.headers["X-Request-ID"] = request_id

        return response

    except Exception:
        duration = time.perf_counter() - start_time

        logger.exception(
            "request_id=%s method=%s path=%s duration=%.3fs",
            request_id,
            request.method,
            request.url.path,
            duration
        )

        raise


# =====================================================
# GLOBAL ERROR HANDLER
# =====================================================

@app.exception_handler(Exception)
async def global_exception_handler(
    request: Request,
    error: Exception
):
    request_id = getattr(request.state, "request_id", "unknown")

    logger.exception(
        "Unhandled error | request_id=%s",
        request_id
    )

    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "Internal server error.",
            "request_id": request_id
        }
    )


# =====================================================
# ROOT & HEALTH ENDPOINTS
# =====================================================

@app.get("/")
def root():
    return {
        "application": APP_NAME,
        "version": APP_VERSION,
        "message": "NEXUS AI API is running.",
        "documentation": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        status="healthy",
        application=APP_NAME,
        version=APP_VERSION
    )


# =====================================================
# V4 - NORMAL AI CHAT
# =====================================================

@app.post(
    "/api/v1/chat",
    response_model=AgentResponse,
    dependencies=[Depends(verify_api_key)]
)
def chat_endpoint(request: ChatRequest):

    chat_history = []

    for item in request.history:
        if item.role == "user":
            chat_history.append(
                HumanMessage(content=item.content)
            )
        else:
            chat_history.append(
                AIMessage(content=item.content)
            )

    result = run_nexus_agent(
        request.message,
        chat_history
    )

    return AgentResponse(
        success=bool(result.get("success", False)),
        answer=str(result.get("answer", "")),
        metadata={
            "tool_logs": result.get("tool_logs", [])
        }
    )


# =====================================================
# V5 - ADVANCED AGENT
# =====================================================

@app.post(
    "/api/v1/agent/advanced",
    response_model=AgentResponse,
    dependencies=[Depends(verify_api_key)]
)
def advanced_agent_endpoint(request: AgentRequest):

    result = run_v5_agent(request.message)

    return AgentResponse(
        success=bool(result.get("success", False)),
        answer=str(result.get("answer", "")),
        metadata={
            "plan": result.get("plan"),
            "execution_logs": result.get("execution_logs", [])
        }
    )


# =====================================================
# V6 - MULTI-AGENT SYSTEM
# =====================================================

@app.post(
    "/api/v1/agent/multi",
    response_model=AgentResponse,
    dependencies=[Depends(verify_api_key)]
)
def multi_agent_endpoint(request: AgentRequest):

    result = run_v6_agent(request.message)

    return AgentResponse(
        success=bool(result.get("success", False)),
        answer=str(result.get("answer", "")),
        metadata={
            "route": result.get("route"),
            "routing_fallback": result.get("routing_fallback"),
            "agent_results": result.get("agent_results", []),
            "supervisor_summary": result.get("supervisor_summary")
        }
    )
