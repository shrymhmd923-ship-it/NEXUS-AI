import os

"""
NEXUS AI V6 - Specialized Agents
Uses the existing local Ollama model and V5 engine.
"""

from langchain_ollama import ChatOllama
from v5_engine import run_v5_agent

MODEL_NAME = "qwen2.5:1.5b"

agent_llm = ChatOllama(
    model=MODEL_NAME,
    temperature=0,
    base_url=os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434"
    )
)

def _invoke_agent(role, user_input, extra_context=None):
    context = extra_context or "No additional context was provided."

    prompt = f"""
You are the {role} of NEXUS AI, a specialized AI agent.

Your task:
{user_input}

Additional context:
{context}

Rules:
- Respond in the same language as the user's request.
- Stay within your specialty.
- Be accurate and transparent about limitations.
- Do not claim to have browsed the internet, opened files, or executed code unless a tool actually did so.
- If information is missing, say what is missing.
- Do not invent tool outputs, test results, or sources.
"""
    response = agent_llm.invoke(prompt)
    return response.content


def research_agent(user_input, extra_context=None):
    """Analyze a question using available context and model knowledge; no live web search."""
    return _invoke_agent(
        "Research and Knowledge Agent",
        user_input,
        extra_context
    )


def coding_agent(user_input, extra_context=None):
    """Generate, explain, debug, or review code; code is not executed here."""
    prompt = f"""
You are the Coding Agent of NEXUS AI.

User request:
{user_input}

Additional context:
{extra_context or "No additional context."}

Requirements:
- Respond in the user's language.
- For code requests, provide complete, runnable code when enough information exists.
- Explain assumptions and dependencies.
- Do not claim that code was executed or tested.
- Do not invent files, APIs, or project structure.
- Prefer safe, maintainable code.
"""
    response = agent_llm.invoke(prompt)
    return response.content


def data_analyst_agent(user_input):
    """
    Delegate calculations, date/time, and text-statistics tasks to the existing
    V5 planner/executor so the existing safe tools are reused.
    """
    result = run_v5_agent(user_input)
    return {
        "success": bool(result.get("success")),
        "answer": result.get("answer", "No answer returned."),
        "plan": result.get("plan"),
        "execution_logs": result.get("execution_logs", [])
    }


def planning_agent(user_input):
    """
    Use the existing V5 planning and execution engine.
    This agent can execute only the tools currently registered in V4.
    """
    result = run_v5_agent(user_input)
    return {
        "success": bool(result.get("success")),
        "answer": result.get("answer", "No answer returned."),
        "plan": result.get("plan"),
        "execution_logs": result.get("execution_logs", [])
    }
