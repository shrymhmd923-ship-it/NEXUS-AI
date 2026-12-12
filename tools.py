
import ast
import operator
from datetime import datetime

from langchain_core.tools import tool


# ==========================================
# SAFE CALCULATOR ENGINE
# ==========================================

ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def safe_calculate(node):

    if isinstance(node, ast.Expression):
        return safe_calculate(node.body)

    # Numbers only
    if isinstance(node, ast.Constant):

        if isinstance(node.value, bool):
            raise ValueError("Boolean values are not allowed.")

        if isinstance(node.value, (int, float)):
            return node.value

        raise ValueError("Only numbers are allowed.")

    # Binary operations
    if isinstance(node, ast.BinOp):

        operation = ALLOWED_OPERATORS.get(type(node.op))

        if operation is None:
            raise ValueError("Unsupported mathematical operation.")

        left = safe_calculate(node.left)
        right = safe_calculate(node.right)

        if isinstance(node.op, ast.Pow) and abs(right) > 10:
            raise ValueError("Exponent is too large.")

        result = operation(left, right)

        if abs(result) > 1e100:
            raise ValueError("Result is too large.")

        return result

    # Positive and negative numbers
    if isinstance(node, ast.UnaryOp):

        value = safe_calculate(node.operand)

        if isinstance(node.op, ast.UAdd):
            return value

        if isinstance(node.op, ast.USub):
            return -value

    raise ValueError("Invalid mathematical expression.")


# ==========================================
# TOOL 1: CALCULATOR
# ==========================================

@tool
def calculator(expression: str) -> str:
    """
    Calculate mathematical expressions accurately.

    Use this tool when the user asks for arithmetic,
    mathematical calculations, percentages, or equations.

    Example: 100 * 5 / 100
    """

    try:

        tree = ast.parse(expression, mode="eval")

        result = safe_calculate(tree)

        return f"Calculation result: {result}"

    except Exception as error:

        return f"Calculation error: {error}"


# ==========================================
# TOOL 2: DATE AND TIME
# ==========================================

@tool
def get_current_datetime() -> str:
    """
    Get the current local date and time.

    Use this tool when the user asks about today's date,
    current time, or the current day.
    """

    current_time = datetime.now().astimezone()

    return current_time.strftime(
        "Date: %Y-%m-%d\nTime: %H:%M:%S\nDay: %A"
    )


# ==========================================
# TOOL 3: TEXT ANALYZER
# ==========================================

@tool
def analyze_text(text: str) -> str:
    """
    Analyze a text and return useful statistics.

    Use this tool when the user asks to count words,
    characters, spaces, or lines in a text.
    """

    words = text.split()

    word_count = len(words)

    character_count = len(text)

    characters_without_spaces = len(
        "".join(text.split())
    )

    line_count = len(text.splitlines())

    return (
        f"Word count: {word_count}\n"
        f"Characters including spaces: {character_count}\n"
        f"Characters without whitespace: {characters_without_spaces}\n"
        f"Lines: {line_count}"
    )


# ==========================================
# AVAILABLE NEXUS TOOLS
# ==========================================

NEXUS_TOOLS = [
    calculator,
    get_current_datetime,
    analyze_text
]


if __name__ == "__main__":

    print("NEXUS AI TOOLS")
    print("=" * 40)

    for tool_item in NEXUS_TOOLS:

        print(f"Tool Name: {tool_item.name}")
        print(f"Description: {tool_item.description}")
        print("-" * 40)
