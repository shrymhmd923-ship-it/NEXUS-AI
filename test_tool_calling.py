
from langchain_ollama import ChatOllama
from tools import NEXUS_TOOLS


# ==========================================
# INITIALIZE QWEN
# ==========================================

llm = ChatOllama(
    model="qwen2.5:1.5b",
    temperature=0
)


# ==========================================
# BIND TOOLS
# ==========================================

llm_with_tools = llm.bind_tools(NEXUS_TOOLS)


# ==========================================
# TEST QUESTIONS
# ==========================================

questions = [
    "Calculate 125 multiplied by 8.",
    "What is the current date and time?",
    "Analyze this text: NEXUS AI is an intelligent personal assistant."
]


# ==========================================
# TEST TOOL CALLING
# ==========================================

for question in questions:

    print("\n" + "=" * 60)
    print("USER:", question)

    response = llm_with_tools.invoke(question)

    print("\nAI RESPONSE:")
    print(response.content)

    print("\nTOOL CALLS:")

    if response.tool_calls:

        for call in response.tool_calls:

            print("Tool:", call["name"])
            print("Arguments:", call["args"])

    else:

        print("No tool was requested.")
