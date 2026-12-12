
import streamlit as st

from memory import (
    init_db,
    create_conversation,
    save_message,
    get_messages,
    get_conversations,
    update_conversation_title
)

from langchain_core.messages import HumanMessage, AIMessage

from agent_engine import run_nexus_agent
from v3_interface import render_document_qa
from v5_engine import run_v5_agent
from v6_engine import run_v6_agent


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="NEXUS AI",
    page_icon=None,
    layout="centered"
)


# ==========================================
# INITIALIZATION
# ==========================================

init_db()


# ==========================================
# SESSION STATE
# ==========================================

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "current_page" not in st.session_state:
    st.session_state.current_page = "AI Chat"

if "advanced_agent_messages" not in st.session_state:
    st.session_state.advanced_agent_messages = []

if "multi_agent_messages" not in st.session_state:
    st.session_state.multi_agent_messages = []


# ==========================================
# HELPER FUNCTIONS
# ==========================================

AGENT_NAMES = {
    "research": "Research Agent",
    "data_analyst": "Data Analyst Agent",
    "coding": "Coding Agent",
    "planning": "Planning Agent"
}


def display_v6_result(result):

    # Final answer
    answer = result.get(
        "answer",
        "NEXUS could not generate an answer."
    )

    st.markdown(answer)

    st.divider()

    # Execution status
    if result.get("success"):
        st.success("All selected agents completed successfully.")
    else:
        st.warning("One or more agents could not complete the task.")

    # Supervisor routing
    route = result.get("route")

    if route:

        with st.expander("View Supervisor Routing"):

            st.markdown("### Selected Agents")

            for agent in route.get("agents", []):

                agent_name = AGENT_NAMES.get(
                    agent,
                    agent
                )

                st.markdown(f"- {agent_name}")

            st.markdown("### Routing Reason")

            st.write(
                route.get(
                    "reason",
                    "No routing reason available."
                )
            )

            if result.get("routing_fallback"):

                st.info(
                    "The deterministic fallback routing system was used."
                )

    # Individual agent results
    agent_results = result.get(
        "agent_results",
        []
    )

    if agent_results:

        with st.expander("View Individual Agent Results"):

            for index, agent_result in enumerate(
                agent_results,
                start=1
            ):

                agent_key = agent_result.get(
                    "agent",
                    "unknown"
                )

                agent_name = AGENT_NAMES.get(
                    agent_key,
                    agent_key
                )

                st.markdown(
                    f"### {index}. {agent_name}"
                )

                if agent_result.get("success"):

                    st.success("Execution completed")

                else:

                    st.error("Execution failed")

                st.markdown("**Agent Output:**")

                st.markdown(
                    str(
                        agent_result.get(
                            "output",
                            "No output returned."
                        )
                    )
                )

                # Display specialist metadata
                metadata = agent_result.get(
                    "metadata",
                    {}
                )

                if metadata:

                    st.markdown("**Additional Details:**")

                    st.json(metadata)

                st.divider()

    # Supervisor summary
    summary = result.get("supervisor_summary")

    if summary:

        with st.expander("View Multi-Agent Summary"):

            st.json(summary)


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("NEXUS AI")

    st.caption("Your Personal AI Assistant")

    st.divider()

    selected_page = st.radio(
        "Navigation",
        [
            "AI Chat",
            "Document Intelligence",
            "Advanced Agent",
            "Multi-Agent System"
        ],
        key="navigation"
    )

    st.session_state.current_page = selected_page

    st.divider()

    # ======================================
    # AI CHAT CONVERSATIONS
    # ======================================

    if selected_page == "AI Chat":

        st.subheader("Conversations")

        if st.button(
            "＋ New Chat",
            use_container_width=True
        ):

            conversation_id = create_conversation()

            st.session_state.conversation_id = conversation_id
            st.session_state.messages = []

            st.rerun()

        conversations = get_conversations()

        for conversation in conversations:

            conversation_id = conversation[0]
            title = conversation[1]

            if st.button(
                title,
                key=f"conversation_{conversation_id}",
                use_container_width=True
            ):

                st.session_state.conversation_id = conversation_id

                saved_messages = get_messages(conversation_id)

                st.session_state.messages = [
                    {
                        "role": role,
                        "content": content
                    }
                    for role, content in saved_messages
                ]

                st.rerun()


# ==========================================
# DOCUMENT INTELLIGENCE - V3
# ==========================================

if st.session_state.current_page == "Document Intelligence":

    st.title("Document Intelligence")

    st.caption(
        "Upload documents and ask questions about their content."
    )

    render_document_qa()


# ==========================================
# ADVANCED AI AGENT - V5
# ==========================================

elif st.session_state.current_page == "Advanced Agent":

    st.title("NEXUS AI - Advanced Agent")

    st.caption(
        "An intelligent agent that plans tasks, "
        "executes tools, and manages dependencies."
    )

    st.divider()

    # Display Advanced Agent conversation history

    for message in st.session_state.advanced_agent_messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Advanced Agent input

    user_input = st.chat_input(
        "Give NEXUS a complex task...",
        key="advanced_agent_input"
    )

    if user_input:

        # Display user message

        with st.chat_message("user"):
            st.markdown(user_input)

        st.session_state.advanced_agent_messages.append({
            "role": "user",
            "content": user_input
        })

        # Run V5 Agent

        with st.chat_message("assistant"):

            with st.spinner(
                "NEXUS is planning and executing your task..."
            ):

                try:

                    result = run_v5_agent(user_input)

                    answer = result.get(
                        "answer",
                        "NEXUS could not generate an answer."
                    )

                    # Display final answer

                    st.markdown(answer)

                    # Display execution plan

                    plan = result.get("plan")

                    if plan:

                        with st.expander(
                            "View Task Execution Plan"
                        ):

                            st.json(plan)

                    # Display execution logs

                    execution_logs = result.get(
                        "execution_logs",
                        []
                    )

                    if execution_logs:

                        with st.expander(
                            "View Execution Details"
                        ):

                            for index, log in enumerate(
                                execution_logs,
                                start=1
                            ):

                                st.markdown(
                                    f"### Step {index}"
                                )

                                st.json(log)

                                st.divider()

                    # Display execution status

                    if result.get("success"):

                        st.success(
                            "All planned operations completed successfully."
                        )

                    else:

                        st.warning(
                            "The agent could not complete all planned operations."
                        )

                except Exception as error:

                    answer = f"An error occurred: {error}"

                    st.error(answer)

        # Save assistant response in session history

        st.session_state.advanced_agent_messages.append({
            "role": "assistant",
            "content": answer
        })


# ==========================================
# MULTI-AGENT SYSTEM - V6
# ==========================================

elif st.session_state.current_page == "Multi-Agent System":

    st.title("NEXUS AI - Multi-Agent System")

    st.caption(
        "A Supervisor coordinates specialized AI agents "
        "to solve different types of tasks."
    )

    st.divider()

    # Display V6 conversation history

    for message in st.session_state.multi_agent_messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    # V6 user input

    user_input = st.chat_input(
        "Give NEXUS a task for its Multi-Agent System...",
        key="multi_agent_input"
    )

    if user_input:

        # Display user message

        with st.chat_message("user"):

            st.markdown(user_input)

        st.session_state.multi_agent_messages.append({
            "role": "user",
            "content": user_input
        })

        # Run V6 Multi-Agent System

        with st.chat_message("assistant"):

            with st.spinner(
                "Supervisor is selecting and coordinating agents..."
            ):

                try:

                    result = run_v6_agent(user_input)

                    answer = result.get(
                        "answer",
                        "NEXUS Multi-Agent System could not generate an answer."
                    )

                    # Display answer and agent details

                    display_v6_result(result)

                except Exception as error:

                    answer = f"An error occurred: {error}"

                    st.error(answer)

        # Save assistant response in V6 session history

        st.session_state.multi_agent_messages.append({
            "role": "assistant",
            "content": answer
        })


# ==========================================
# NEXUS AI AGENT CHAT - V1 / V2 / V4
# ==========================================

else:

    st.title("NEXUS AI")

    st.caption("Your Personal AI Assistant")

    st.divider()

    # Create conversation automatically

    if st.session_state.conversation_id is None:

        conversation_id = create_conversation()

        st.session_state.conversation_id = conversation_id

        st.session_state.messages = []

    # Display conversation history

    for message in st.session_state.messages:

        role = message["role"]
        content = message["content"]

        with st.chat_message(role):

            st.markdown(content)

    # User input

    user_input = st.chat_input(
        "Ask NEXUS anything...",
        key="normal_chat_input"
    )

    if user_input:

        # Display user message

        with st.chat_message("user"):

            st.markdown(user_input)

        # Save user message

        save_message(
            st.session_state.conversation_id,
            "user",
            user_input
        )

        st.session_state.messages.append({
            "role": "user",
            "content": user_input
        })

        # Prepare previous conversation history

        chat_history = []

        for message in st.session_state.messages[:-1]:

            if message["role"] == "user":

                chat_history.append(
                    HumanMessage(content=message["content"])
                )

            elif message["role"] == "assistant":

                chat_history.append(
                    AIMessage(content=message["content"])
                )

        # Run NEXUS V4 Agent

        with st.chat_message("assistant"):

            with st.spinner("NEXUS is thinking..."):

                try:

                    result = run_nexus_agent(
                        user_input,
                        chat_history
                    )

                    answer = result["answer"]

                    st.markdown(answer)

                    # Display tool execution details

                    if result["tool_logs"]:

                        with st.expander(
                            "View Tool Execution Details"
                        ):

                            for log in result["tool_logs"]:

                                st.markdown(
                                    f"**Tool:** `{log['tool']}`"
                                )

                                st.markdown("**Arguments:**")

                                st.json(log["arguments"])

                                st.markdown("**Result:**")

                                st.code(log["result"])

                                st.divider()

                    if not result["success"]:

                        st.warning(
                            "NEXUS could not complete all requested operations."
                        )

                except Exception as error:

                    answer = f"An error occurred: {error}"

                    st.error(answer)

        # Save assistant response

        save_message(
            st.session_state.conversation_id,
            "assistant",
            answer
        )

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

        # Update conversation title

        if len(st.session_state.messages) == 2:

            title = user_input[:40]

            update_conversation_title(
                st.session_state.conversation_id,
                title
            )
