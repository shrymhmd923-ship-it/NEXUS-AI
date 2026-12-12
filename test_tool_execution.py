
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, ToolMessage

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

tool_map = {
    tool.name: tool
    for tool in NEXUS_TOOLS
}


# ==========================================
# TOOL EXECUTION ENGINE
# ==========================================

def run_agent(user_question):

    print("\n" + "=" * 60)
    print("USER:", user_question)

    messages = [
        HumanMessage(content=user_question)
    ]

    max_iterations = 5

    for step in range(max_iterations):

        # Ask Qwen what to do
        response = llm_with_tools.invoke(messages)

        # Save the AI response
        messages.append(response)

        # Stop if no more tools are requested
        if not response.tool_calls:

            print("\nNEXUS FINAL ANSWER:")
            print(response.content)

            return response.content

        # Execute requested tools
        for call in response.tool_calls:

            tool_name = call["name"]
            tool_args = call["args"]

            print("\nTOOL SELECTED:", tool_name)
            print("TOOL ARGUMENTS:", tool_args)

            selected_tool = tool_map.get(tool_name)

            if selected_tool is None:

                result = f"Unknown tool: {tool_name}"

            else:

                try:

                    result = selected_tool.invoke(tool_args)

                except Exception as error:

                    result = f"Tool execution error: {error}"

            print("TOOL RESULT:", result)

            # Return the result to Qwen
            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=call["id"]
                )
            )

    print("\nMaximum tool iterations reached.")

    return None


# ==========================================
# TEST CASES
# ==========================================

questions = [

    "Calculate 125 multiplied by 8.",

    "What is the current date and time?",

    "Analyze this text: NEXUS AI is an intelligent personal assistant."

]


# ==========================================
# RUN TESTS
# ==========================================

if __name__ == "__main__":

    for question in questions:

        run_agent(question)
