import os
import json
import re

from langchain_ollama import ChatOllama

planner_llm = ChatOllama(
    model="qwen2.5:1.5b",
    temperature=0,
    base_url=os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434"
    )
)

ALLOWED_TOOLS = [
    "calculator",
    "get_current_datetime",
    "analyze_text",
    "none"
]


def extract_json(text):
    """
    Extract JSON safely from the model response.
    """

    text = text.strip()

    text = re.sub(
        r"^```(?:json)?\s*",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"\s*```$",
        "",
        text
    )

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("No valid JSON object found.")

    json_text = text[start:end + 1]

    return json.loads(json_text)


def create_task_plan(user_input, feedback=None):
    """
    Ask the LLM to create an executable task plan.
    """

    feedback_text = ""

    if feedback:
        feedback_text = f"""
PREVIOUS PLAN ERROR:
{feedback}

Fix the problem and return a valid plan.
"""

    prompt = f"""
You are the planning engine of NEXUS AI.

Your job is to convert the user's request into a clear
and executable task plan.

AVAILABLE TOOLS:

1. calculator
Arguments:
{{"expression": "450 * 12"}}

2. get_current_datetime
Arguments:
{{}}

3. analyze_text
Arguments:
{{"text": "Text to analyze"}}

4. none
Arguments:
{{}}

RULES:

- Return ONLY valid JSON.
- Maximum 5 steps.
- Step numbers must start from 1.
- Use only the available tools.
- Use calculator for mathematical calculations.
- Use get_current_datetime for date and time requests.
- Use analyze_text for word and character analysis.
- Use none when the user only needs an explanation or normal conversation.
- Do not invent tool outputs.
- Do not execute calculations mentally when calculator is available.
- Keep arguments in the correct format.

DEPENDENCIES:

A step can use the result of an earlier step.

Example:

Step 1:
{{
    "step": 1,
    "description": "Calculate 450 multiplied by 12",
    "tool": "calculator",
    "arguments": {{
        "expression": "450 * 12"
    }},
    "depends_on": []
}}

Step 2:
{{
    "step": 2,
    "description": "Multiply the previous result by 2",
    "tool": "calculator",
    "arguments": {{
        "expression": "{{{{step_1.value}}}} * 2"
    }},
    "depends_on": [1]
}}

IMPORTANT:

- Use the exact placeholder format:
  {{{{step_1.value}}}}

- Every referenced step must appear in depends_on.
- Dependencies must refer to earlier steps only.
- Do not add unnecessary dependencies.
- If no tool is needed, create one step using none.

EXPECTED JSON FORMAT:

{{
    "goal": "Short description of the user's goal",
    "steps": [
        {{
            "step": 1,
            "description": "Step description",
            "tool": "calculator",
            "arguments": {{
                "expression": "10 * 5"
            }},
            "depends_on": []
        }}
    ]
}}

USER REQUEST:
{user_input}

{feedback_text}

Return the JSON plan now.
"""

    response = planner_llm.invoke(prompt)

    return extract_json(response.content)
