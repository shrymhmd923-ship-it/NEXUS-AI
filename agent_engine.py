import os
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, ToolMessage

from tools import NEXUS_TOOLS


# ==========================================
# INITIALIZE MODEL
# ==========================================
llm = ChatOllama(
    model="qwen2.5:1.5b",
    temperature=0,
    base_url=os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434"
    )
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
# NEXUS AGENT ENGINE
# ==========================================

def run_nexus_agent(user_input, chat_history=None):

    if chat_history is None:
        chat_history = []

    messages = list(chat_history)

    messages.append(
        HumanMessage(content=user_input)
    )

    tool_logs = []

    max_iterations = 5

    for step in range(max_iterations):

        response = llm_with_tools.invoke(messages)

        messages.append(response)

        # No more tools: return final answer
        if not response.tool_calls:

            return {
                "answer": response.content,
                "tool_logs": tool_logs,
                "success": True
            }

        # Execute requested tools
        for call in response.tool_calls:

            tool_name = call["name"]
            tool_args = call["args"]
            tool_id = call["id"]

            selected_tool = tool_map.get(tool_name)

            if selected_tool is None:

                result = f"Unknown tool: {tool_name}"

            else:

                try:

                    result = selected_tool.invoke(tool_args)

                except Exception as error:

                    result = f"Tool execution error: {error}"

            tool_logs.append({
                "tool": tool_name,
                "arguments": tool_args,
                "result": str(result)
            })

            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=tool_id
                )
            )

    return {
        "answer": "I couldn't complete the request within the tool execution limit.",
        "tool_logs": tool_logs,
        "success": False
    }
