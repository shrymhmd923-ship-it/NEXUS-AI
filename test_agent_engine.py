
from agent_engine import run_nexus_agent


questions = [
    "Calculate 250 multiplied by 4.",
    "What is the current date and time?",
    "Count the words in this sentence: NEXUS AI can use external tools."
]


for question in questions:

    print("\n" + "=" * 60)
    print("USER:", question)

    result = run_nexus_agent(question)

    print("\nTOOL LOGS:")

    for log in result["tool_logs"]:

        print("Tool:", log["tool"])
        print("Arguments:", log["arguments"])
        print("Result:", log["result"])

    print("\nNEXUS ANSWER:")
    print(result["answer"])

    print("\nSUCCESS:", result["success"])
