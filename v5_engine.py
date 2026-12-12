import os
import json
import re

from langchain_ollama import ChatOllama

from planner import create_task_plan
from tools import NEXUS_TOOLS


final_llm = ChatOllama(
    model="qwen2.5:1.5b",
    temperature=0,
    base_url=os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434"
    )
)


# --------------------------------------------------
# TOOL REGISTRY
# --------------------------------------------------

TOOL_MAP = {
    tool.name: tool
    for tool in NEXUS_TOOLS
}


ALLOWED_TOOLS = {
    "calculator",
    "get_current_datetime",
    "analyze_text",
    "none"
}


# --------------------------------------------------
# PLAN VALIDATION
# --------------------------------------------------

def validate_plan(plan):
    """Validate the structure and logic of a task plan."""

    if not isinstance(plan, dict):
        raise ValueError("Plan must be a dictionary.")

    if not isinstance(plan.get("goal"), str):
        raise ValueError("Plan goal must be a string.")

    steps = plan.get("steps")

    if not isinstance(steps, list):
        raise ValueError("Plan steps must be a list.")

    if len(steps) > 5:
        raise ValueError("Maximum number of steps is 5.")

    placeholder_pattern = re.compile(
        r"\{\{step_(\d+)\.value\}\}"
    )

    for index, step in enumerate(steps, start=1):

        if not isinstance(step, dict):
            raise ValueError(
                f"Step {index} must be a dictionary."
            )

        if step.get("step") != index:
            raise ValueError(
                f"Invalid step number. Expected {index}."
            )

        if not isinstance(step.get("description"), str):
            raise ValueError(
                f"Step {index} description must be a string."
            )

        tool_name = step.get("tool")

        if tool_name not in ALLOWED_TOOLS:
            raise ValueError(
                f"Unsupported tool in step {index}: {tool_name}"
            )

        arguments = step.get("arguments")

        if not isinstance(arguments, dict):
            raise ValueError(
                f"Arguments in step {index} must be a dictionary."
            )

        dependencies = step.get("depends_on")

        if not isinstance(dependencies, list):
            raise ValueError(
                f"Dependencies in step {index} must be a list."
            )

        if len(dependencies) != len(set(dependencies)):
            raise ValueError(
                f"Duplicate dependencies in step {index}."
            )

        for dependency in dependencies:

            if not isinstance(dependency, int):
                raise ValueError(
                    "Dependency must be an integer."
                )

            if dependency < 1 or dependency >= index:
                raise ValueError(
                    f"Invalid dependency in step {index}."
                )

        # Validate tool arguments.

        if tool_name == "calculator":

            if not isinstance(arguments.get("expression"), str):
                raise ValueError(
                    f"Calculator step {index} needs an expression."
                )

        elif tool_name == "analyze_text":

            if not isinstance(arguments.get("text"), str):
                raise ValueError(
                    f"Analyze_text step {index} needs text."
                )

        elif tool_name in {
            "get_current_datetime",
            "none"
        }:

            if arguments:
                raise ValueError(
                    f"{tool_name} does not need arguments."
                )

        # Validate dependencies and placeholders.

        arguments_text = json.dumps(
            arguments,
            ensure_ascii=False
        )

        referenced_steps = {
            int(number)
            for number in placeholder_pattern.findall(
                arguments_text
            )
        }

        for referenced_step in referenced_steps:

            if referenced_step not in dependencies:
                raise ValueError(
                    f"Step {index} references step "
                    f"{referenced_step} but does not declare it "
                    f"in depends_on."
                )

            if referenced_step >= index:
                raise ValueError(
                    "A step cannot reference a future step."
                )

    return True


# --------------------------------------------------
# VALUE EXTRACTION
# --------------------------------------------------

def extract_numeric_value(result):
    """Extract a numeric result from calculator output."""

    if isinstance(result, (int, float)):
        return result

    if isinstance(result, dict):

        if "result" in result:
            return extract_numeric_value(result["result"])

        if "output" in result:
            return extract_numeric_value(result["output"])

    text = str(result).replace(",", "")

    numbers = re.findall(
        r"[-+]?(?:\d+\.\d+|\d+|\.\d+)",
        text
    )

    if not numbers:
        raise ValueError(
            "Could not extract a numeric result."
        )

    return float(numbers[-1])


# --------------------------------------------------
# DEPENDENCY RESOLUTION
# --------------------------------------------------

def resolve_value(value, completed_steps):
    """Replace placeholders with previous step values."""

    if isinstance(value, dict):

        return {
            key: resolve_value(item, completed_steps)
            for key, item in value.items()
        }

    if isinstance(value, list):

        return [
            resolve_value(item, completed_steps)
            for item in value
        ]

    if not isinstance(value, str):
        return value

    pattern = re.compile(
        r"\{\{step_(\d+)\.value\}\}"
    )

    def replace_placeholder(match):

        step_number = int(match.group(1))

        if step_number not in completed_steps:
            raise ValueError(
                f"Step {step_number} has no available result."
            )

        step_value = completed_steps[step_number]["value"]

        if step_value is None:
            raise ValueError(
                f"Step {step_number} has no usable value."
            )

        return str(step_value)

    return pattern.sub(replace_placeholder, value)


# --------------------------------------------------
# TOOL EXECUTION
# --------------------------------------------------

def execute_tool(tool_name, arguments):
    """
    Execute one tool and return a standardized result.
    Preserve original tool errors instead of treating them as values.
    """

    if tool_name == "none":

        return {
            "success": True,
            "result": "No tool required.",
            "value": None
        }

    if tool_name not in TOOL_MAP:

        return {
            "success": False,
            "result": f"Tool not found: {tool_name}",
            "value": None
        }

    try:

        tool = TOOL_MAP[tool_name]

        if hasattr(tool, "invoke"):
            result = tool.invoke(arguments)
        else:
            result = tool(**arguments)

        # Preserve calculator errors.

        if tool_name == "calculator":

            result_text = str(result)

            if (
                "calculation error" in result_text.lower()
                or "error:" in result_text.lower()
            ):
                return {
                    "success": False,
                    "result": result_text,
                    "value": None
                }

            numeric_value = extract_numeric_value(result)

            return {
                "success": True,
                "result": result_text,
                "value": numeric_value
            }

        return {
            "success": True,
            "result": str(result),
            "value": str(result)
        }

    except Exception as error:

        return {
            "success": False,
            "result": f"Execution error: {error}",
            "value": None
        }


# --------------------------------------------------
# FINAL ANSWER
# --------------------------------------------------

def generate_final_answer(user_input, plan, execution_logs):
    """
    Generate a grounded final answer.
    Never ask the LLM to invent a result after execution failure.
    """

    failed_steps = [
        log
        for log in execution_logs
        if not log["success"]
    ]

    if failed_steps:

        has_arabic = any(
            "\u0600" <= char <= "\u06FF"
            for char in user_input
        )

        failure_details = []

        for log in failed_steps:

            failure_details.append(
                f"- {log['description']}: {log['result']}"
            )

        details = "\n".join(failure_details)

        if has_arabic:

            return (
                "لم أتمكن من إكمال الطلب بسبب فشل إحدى خطوات التنفيذ.\n\n"
                "تفاصيل الأخطاء:\n"
                f"{details}\n\n"
                "لم يتم إنتاج نتيجة نهائية موثوقة، "
                "ولن أفترض أو أخترع نتيجة للخطوات التي فشلت."
            )

        return (
            "I could not complete the request because "
            "one or more execution steps failed.\n\n"
            "Failure details:\n"
            f"{details}\n\n"
            "No valid final result was produced. "
            "I will not invent a result for a failed calculation."
        )

    context = {
        "user_request": user_input,
        "goal": plan["goal"],
        "execution_results": execution_logs
    }

    prompt = f"""
You are NEXUS AI.

Answer the user's original request using the execution report.

RULES:

- Answer in the same language as the user.
- Use actual tool results.
- Never invent calculations, dates, or tool outputs.
- Explain dependencies when relevant.
- Do not expose internal JSON or implementation details.
- If no tools were needed, answer normally.

EXECUTION REPORT:

{json.dumps(context, ensure_ascii=False, indent=2)}

Write the final answer:
"""

    response = final_llm.invoke(prompt)

    return response.content


# --------------------------------------------------
# PLAN RETRY
# --------------------------------------------------

def build_plan_with_retry(user_input, max_attempts=2):
    """Generate a plan and retry if validation fails."""

    feedback = None
    last_error = None

    for attempt in range(max_attempts):

        try:

            plan = create_task_plan(
                user_input,
                feedback=feedback
            )

            validate_plan(plan)

            return plan

        except Exception as error:

            last_error = str(error)

            feedback = (
                f"Attempt {attempt + 1} failed: {last_error}"
            )

    raise ValueError(
        f"Could not create a valid plan: {last_error}"
    )


# --------------------------------------------------
# MAIN V5 AGENT
# --------------------------------------------------

def run_v5_agent(user_input):
    """Run the complete V5 planning and execution workflow."""

    execution_logs = []
    completed_steps = {}

    try:

        # 1. Create and validate the plan.

        plan = build_plan_with_retry(user_input)

        # 2. Execute steps sequentially.

        for step in plan["steps"]:

            step_number = step["step"]
            tool_name = step["tool"]
            dependencies = step["depends_on"]

            log = {
                "step": step_number,
                "description": step["description"],
                "tool": tool_name,
                "arguments": step["arguments"],
                "success": False,
                "result": "",
                "value": None
            }

            # 3. Check dependencies.

            failed_dependencies = [
                dependency
                for dependency in dependencies
                if (
                    dependency not in completed_steps
                    or not completed_steps[dependency]["success"]
                )
            ]

            if failed_dependencies:

                log["result"] = (
                    "Skipped because dependencies failed: "
                    f"{failed_dependencies}"
                )

                execution_logs.append(log)

                completed_steps[step_number] = {
                    "success": False,
                    "result": log["result"],
                    "value": None
                }

                continue

            # 4. Resolve previous step values.

            try:

                resolved_arguments = resolve_value(
                    step["arguments"],
                    completed_steps
                )

            except Exception as error:

                log["result"] = (
                    f"Dependency resolution error: {error}"
                )

                execution_logs.append(log)

                completed_steps[step_number] = {
                    "success": False,
                    "result": log["result"],
                    "value": None
                }

                continue

            log["arguments"] = resolved_arguments

            # 5. Execute the selected tool.

            tool_result = execute_tool(
                tool_name,
                resolved_arguments
            )

            log["success"] = tool_result["success"]
            log["result"] = tool_result["result"]
            log["value"] = tool_result["value"]

            execution_logs.append(log)

            completed_steps[step_number] = tool_result

        # 6. Generate final answer.

        answer = generate_final_answer(
            user_input,
            plan,
            execution_logs
        )

        overall_success = all(
            log["success"]
            for log in execution_logs
        )

        return {
            "success": overall_success,
            "answer": answer,
            "plan": plan,
            "execution_logs": execution_logs
        }

    except Exception as error:

        return {
            "success": False,
            "answer": (
                "NEXUS AI could not complete the request.\n"
                f"Error: {error}"
            ),
            "plan": None,
            "execution_logs": execution_logs
        }


# --------------------------------------------------
# RESULT DISPLAY
# --------------------------------------------------

def print_v5_result(result):

    print("\n" + "#" * 60)
    print("NEXUS AI - V5 ADVANCED AGENT")
    print("#" * 60)

    print("\nPLAN:")

    if result["plan"]:

        print(
            json.dumps(
                result["plan"],
                ensure_ascii=False,
                indent=4
            )
        )

    print("\nEXECUTION LOGS:")

    for log in result["execution_logs"]:

        print("\n" + "-" * 40)

        print("Step:", log["step"])
        print("Description:", log["description"])
        print("Tool:", log["tool"])
        print("Arguments:", log["arguments"])
        print("Success:", log["success"])
        print("Result:", log["result"])

    print("\nFINAL ANSWER:")
    print(result["answer"])

    print("\nOVERALL STATUS:")

    print(
        "SUCCESS"
        if result["success"]
        else "FAILED"
    )

    print("#" * 60)


# --------------------------------------------------
# DIRECT EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    request = (
        "Calculate 450 multiplied by 12, "
        "then multiply the result by 2."
    )

    result = run_v5_agent(request)

    print_v5_result(result)
