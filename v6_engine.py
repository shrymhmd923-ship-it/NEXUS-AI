import os
import json
import re

from langchain_ollama import ChatOllama

from v6_agents import (
    research_agent,
    data_analyst_agent,
    coding_agent,
    planning_agent,
    MODEL_NAME
)

supervisor_llm = ChatOllama(
    model=MODEL_NAME,
    temperature=0,
    base_url=os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434"
    )
)

AVAILABLE_AGENTS = {
    "research": research_agent,
    "data_analyst": data_analyst_agent,
    "coding": coding_agent,
    "planning": planning_agent
}


def _extract_json(text):
    text = str(text).strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Supervisor did not return a JSON object.")
    return json.loads(text[start:end + 1])


def validate_route(route):
    if not isinstance(route, dict):
        raise ValueError("Supervisor route must be a JSON object.")

    agents = route.get("agents")
    if not isinstance(agents, list) or not agents:
        raise ValueError("Supervisor must select at least one agent.")

    if len(agents) > len(AVAILABLE_AGENTS):
        raise ValueError("Supervisor selected too many agents.")

    if len(agents) != len(set(agents)):
        raise ValueError("Supervisor selected duplicate agents.")

    for agent_name in agents:
        if agent_name not in AVAILABLE_AGENTS:
            raise ValueError(f"Unknown agent: {agent_name}")

    reason = route.get("reason", "")
    if not isinstance(reason, str):
        raise ValueError("Route reason must be a string.")

    return True


def fallback_route(user_input):
    """Deterministic routing fallback if the supervisor returns invalid JSON."""
    text = user_input.lower()
    agents = []

    coding_terms = (
        "code", "coding", "python", "debug", "bug", "function",
        "class", "script", "برمجة", "كود", "بايثون", "تصحيح"
    )
    data_terms = (
        "calculate", "calculation", "multiply", "divide", "sum",
        "average", "percentage", "word count", "character count",
        "date", "time", "احسب", "حساب", "اضرب", "اقسم",
        "عدد الكلمات", "عدد الحروف", "التاريخ", "الوقت"
    )
    planning_terms = (
        "plan", "steps", "workflow", "multiple tasks", "then",
        "after that", "organize", "خطة", "خطوات", "مهام",
        "وبعدها", "ثم"
    )

    if any(term in text for term in coding_terms):
        agents.append("coding")

    has_data_intent = any(term in text for term in data_terms)
    has_planning_intent = any(term in text for term in planning_terms)

    # Planning Agent already delegates supported multi-step execution to V5.
    # Avoid running the same V5 task twice through two separate specialists.
    if has_planning_intent:
        agents.append("planning")
    elif has_data_intent:
        agents.append("data_analyst")

    if not agents:
        agents.append("research")

    return {
        "agents": agents,
        "reason": "Deterministic fallback routing was used."
    }


def route_task(user_input):
    prompt = f"""
You are the Supervisor Agent of NEXUS AI V6.
Select the specialist agents needed for the user's request.

Available agents:
- research: explain concepts, reason about information, summarize provided context.
- data_analyst: calculations, date/time requests, text statistics using existing V4 tools through V5.
- coding: write, explain, debug, or review programming code. It does not execute code.
- planning: multi-step tasks that benefit from a task plan and sequential execution using V5.

Rules:
- Select one or more agents, only when needed.
- Use the fewest agents that can handle the request.
- For simple general questions, choose research.
- For arithmetic/date/time/text-statistics tasks, choose data_analyst.
- For programming tasks, choose coding.
- For multi-step requests requiring orchestration, choose planning.
- Do not select research automatically if another specialist is sufficient.
- Return ONLY JSON in this format:
{{"agents":["research"],"reason":"Short explanation"}}

User request:
{user_input}
"""
    # Use deterministic specialist hints for obvious requests. The LLM
    # Supervisor handles ambiguous requests where keyword routing is insufficient.
    deterministic = fallback_route(user_input)
    if deterministic["agents"] != ["research"]:
        return deterministic, False

    try:
        response = supervisor_llm.invoke(prompt)
        route = _extract_json(response.content)
        validate_route(route)
        return route, False
    except Exception:
        return deterministic, True


def _format_agent_results(results):
    parts = []
    for item in results:
        parts.append(
            f"AGENT: {item['agent']}\n"
            f"STATUS: {'SUCCESS' if item['success'] else 'FAILED'}\n"
            f"OUTPUT:\n{item['output']}"
        )
    return "\n\n---\n\n".join(parts)


def _supervisor_final_answer(user_input, route, results):
    # Avoid asking the LLM to hide or invent a failed tool execution.
    failed = [item for item in results if not item["success"]]
    if failed:
        details = "\n".join(
            f"- {item['agent']}: {item['output']}" for item in failed
        )
        successful = [
            f"- {item['agent']}: {item['output']}"
            for item in results if item["success"]
        ]
        success_text = "\n".join(successful) or "No specialist completed successfully."
        return (
            "لم تكتمل كل أجزاء المهمة. النتائج الناجحة:\n"
            f"{success_text}\n\n"
            "الأجزاء التي تعثرت:\n"
            f"{details}"
        ) if any("\u0600" <= c <= "\u06FF" for c in user_input) else (
            "Not all parts of the task completed successfully.\n\n"
            f"Successful results:\n{success_text}\n\n"
            f"Failed results:\n{details}"
        )

    # If there is only one specialist, preserve its answer verbatim.
    if len(results) == 1:
        return results[0]["output"]

    prompt = f"""
You are the Supervisor Agent of NEXUS AI.
Combine the specialist outputs into one clear answer to the original user.

Rules:
- Answer in the same language as the user.
- Use only the information in the specialist outputs.
- Preserve exact numerical results and tool outputs.
- Resolve repetition, but do not remove important qualifications.
- Do not claim internet research, code execution, or file access unless shown in outputs.
- If agents disagree, state the disagreement rather than inventing a resolution.

Original request:
{user_input}

Selected agents and routing reason:
{json.dumps(route, ensure_ascii=False)}

Specialist outputs:
{_format_agent_results(results)}

Final answer:
"""
    response = supervisor_llm.invoke(prompt)
    return response.content


def run_v6_agent(user_input):
    """Run Supervisor routing, specialist execution, and final synthesis."""
    if not isinstance(user_input, str) or not user_input.strip():
        return {
            "success": False,
            "answer": "Please enter a non-empty request.",
            "route": None,
            "routing_fallback": False,
            "agent_results": [],
            "supervisor_summary": None
        }

    route, used_fallback = route_task(user_input)
    results = []

    for agent_name in route["agents"]:
        try:
            raw_result = AVAILABLE_AGENTS[agent_name](user_input)

            if isinstance(raw_result, dict):
                output = raw_result.get("answer", str(raw_result))
                success = bool(raw_result.get("success", True))
                metadata = {
                    key: value for key, value in raw_result.items()
                    if key not in {"answer", "success"}
                }
            else:
                output = str(raw_result)
                success = bool(output.strip())
                metadata = {}

            results.append({
                "agent": agent_name,
                "success": success,
                "output": output,
                "metadata": metadata
            })

        except Exception as error:
            results.append({
                "agent": agent_name,
                "success": False,
                "output": f"Agent execution error: {error}",
                "metadata": {}
            })

    answer = _supervisor_final_answer(user_input, route, results)
    overall_success = bool(results) and all(
        item["success"] for item in results
    )

    return {
        "success": overall_success,
        "answer": answer,
        "route": route,
        "routing_fallback": used_fallback,
        "agent_results": results,
        "supervisor_summary": {
            "selected_agents": route["agents"],
            "completed_agents": [
                item["agent"] for item in results if item["success"]
            ],
            "failed_agents": [
                item["agent"] for item in results if not item["success"]
            ]
        }
    }


if __name__ == "__main__":
    request = (
        "Calculate 250 multiplied by 4, then analyze this sentence: "
        "NEXUS AI uses multiple specialized agents."
    )
    result = run_v6_agent(request)
    print(json.dumps(result, ensure_ascii=False, indent=2))
