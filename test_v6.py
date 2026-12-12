"""
NEXUS AI V6 integration tests.
These tests call the local Ollama model and may take some time.
Run: python test_v6.py
"""

from v6_engine import (
    run_v6_agent,
    route_task,
    validate_route,
    fallback_route
)


def run_test(name, request, required_agents=None):
    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)
    print("REQUEST:", request)

    result = run_v6_agent(request)

    print("\nSELECTED AGENTS:")
    print(result.get("route"))

    print("\nAGENT RESULTS:")
    for item in result.get("agent_results", []):
        print(f"\nAgent: {item['agent']}")
        print(f"Success: {item['success']}")
        print(f"Output:\n{item['output']}")

    print("\nFINAL ANSWER:")
    print(result["answer"])

    passed = result["success"]

    if required_agents:
        selected = result.get("route", {}).get("agents", [])
        passed = passed and all(
            agent in selected for agent in required_agents
        )

    print("\nTEST RESULT:", "PASSED" if passed else "FAILED")
    return passed


def main():
    print("#" * 65)
    print("NEXUS AI - V6 MULTI-AGENT TEST SUITE")
    print("#" * 65)

    # Test 1: route validation
    print("\nTEST 1: Route validation")
    valid = validate_route({
        "agents": ["data_analyst"],
        "reason": "Arithmetic request"
    })
    assert valid is True
    print("PASSED")

    # Test 2: fallback routing
    print("\nTEST 2: Fallback routing")
    route = fallback_route("Write a Python function to sort a list.")
    assert "coding" in route["agents"]
    print("PASSED:", route)

    # Test 3: reject invalid route
    print("\nTEST 3: Invalid route rejection")
    try:
        validate_route({"agents": ["unknown_agent"], "reason": "bad"})
        raise AssertionError("Invalid agent was accepted.")
    except ValueError:
        print("PASSED")

    # Test 4: data analyst and V5 tool execution
    result_4 = run_test(
        "TEST 4: Data Analyst Agent",
        "Calculate 250 multiplied by 4.",
        required_agents=["data_analyst"]
    )

    # Test 5: coding specialist
    result_5 = run_test(
        "TEST 5: Coding Agent",
        "Write a Python function that checks whether a number is prime.",
        required_agents=["coding"]
    )

    # Test 6: planning specialist / V5 integration
    result_6 = run_test(
        "TEST 6: Planning Agent",
        "Calculate 10 multiplied by 5, then multiply that result by 2.",
        required_agents=["planning"]
    )

    # Test 7: research specialist
    result_7 = run_test(
        "TEST 7: Research Agent",
        "Explain the difference between Machine Learning and Deep Learning.",
        required_agents=["research"]
    )

    # Test 8: empty input handling
    print("\nTEST 8: Empty input handling")
    empty_result = run_v6_agent("   ")
    assert empty_result["success"] is False
    assert empty_result["route"] is None
    print("PASSED")

    outcomes = [
        result_4, result_5, result_6, result_7
    ]

    print("\n" + "#" * 65)
    print("V6 TEST SUMMARY")
    print("#" * 65)
    print("Total tests: 8")
    print("Passed:", 4 + sum(outcomes))
    print("Failed:", 4 - sum(outcomes))
    print(
        "RESULT:",
        "ALL TESTS PASSED" if all(outcomes) else "SOME TESTS FAILED"
    )


if __name__ == "__main__":
    main()
