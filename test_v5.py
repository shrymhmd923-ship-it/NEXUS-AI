
from v5_engine import run_v5_agent


# --------------------------------------------------
# TEST CASES
# --------------------------------------------------

TEST_CASES = [

    {
        "name": "Multi-tool execution",

        "request": (
            "Calculate 250 multiplied by 4, "
            "get the current date and time, "
            "and analyze this sentence: "
            "NEXUS AI can use external tools."
        ),

        "expected_success": True
    },

    {
        "name": "Tool dependency",

        "request": (
            "Calculate 450 multiplied by 12, "
            "then multiply the result by 2."
        ),

        "expected_success": True,
        "expected_value": 10800
    },

    {
        "name": "Reasoning without tools",

        "request": (
            "Explain the difference between "
            "Artificial Intelligence and Machine Learning."
        ),

        "expected_success": True
    },

    {
        "name": "Text analysis",

        "request": (
            "Analyze this text: "
            "NEXUS AI is an advanced local AI assistant."
        ),

        "expected_success": True
    },

    {
        "name": "Division by zero",

        "request": (
            "Calculate 10 divided by 0."
        ),

        "expected_success": False,
        "check_error": True
    },

    {
        "name": "Dependency failure handling",

        "request": (
            "Calculate 10 divided by 0, "
            "then multiply the result by 2."
        ),

        "expected_success": False,
        "check_dependency_failure": True
    }

]


# --------------------------------------------------
# SPECIAL CONDITIONS
# --------------------------------------------------

def check_special_conditions(test, result):

    logs = result["execution_logs"]

    # Dependency failure test.

    if test.get("check_dependency_failure"):

        if len(logs) < 2:

            return False, (
                "Expected at least two execution steps."
            )

        first_step = logs[0]
        second_step = logs[1]

        if first_step["success"]:

            return False, (
                "The first step unexpectedly succeeded."
            )

        if second_step["success"]:

            return False, (
                "The dependent step executed unexpectedly."
            )

        if "Skipped" not in second_step["result"]:

            return False, (
                "The dependent step was not skipped."
            )

        answer = result["answer"].lower()

        if "division by zero" not in answer:

            return False, (
                "Final answer did not explain the error."
            )

        if "final answer is: 0" in answer:

            return False, (
                "The final answer invented a zero result."
            )

        return True, (
            "Failure detected; dependent step skipped; "
            "no result invented."
        )

    # Division by zero test.

    if test.get("check_error"):

        if result["success"]:

            return False, (
                "Division by zero was incorrectly successful."
            )

        if not logs:

            return False, (
                "No execution log was produced."
            )

        if logs[0]["success"]:

            return False, (
                "The invalid calculation unexpectedly succeeded."
            )

        if "division by zero" not in logs[0]["result"].lower():

            return False, (
                "Expected a division by zero error."
            )

        return True, (
            "Division by zero was handled correctly."
        )

    # Dependency calculation test.

    if test.get("expected_value") is not None:

        if len(logs) < 2:

            return False, (
                "Expected two calculation steps."
            )

        final_value = logs[-1]["value"]

        if final_value is None:

            return False, (
                "The final calculation has no numeric value."
            )

        if float(final_value) != test["expected_value"]:

            return False, (
                f"Expected {test['expected_value']}, "
                f"received {final_value}."
            )

        return True, (
            f"Dependency calculation verified: {final_value}"
        )

    return True, "No additional checks required."


# --------------------------------------------------
# RUN TESTS
# --------------------------------------------------

def main():

    passed = 0
    failed = 0

    print("\n")
    print("#" * 65)
    print("NEXUS AI - V5 TEST SUITE")
    print("#" * 65)

    for index, test in enumerate(TEST_CASES, start=1):

        print("\n")
        print("#" * 65)
        print(f"V5 TEST {index}: {test['name']}")
        print("#" * 65)

        print("\nUSER REQUEST:")
        print(test["request"])

        result = run_v5_agent(test["request"])

        print("\nFINAL ANSWER:")
        print(result["answer"])

        print("\nEXECUTION LOGS:")

        for log in result["execution_logs"]:

            print("\nStep:", log["step"])
            print("Tool:", log["tool"])
            print("Success:", log["success"])
            print("Result:", log["result"])

        # Check expected overall status.

        status_correct = (
            result["success"] == test["expected_success"]
        )

        # Check additional conditions.

        special_correct, special_message = (
            check_special_conditions(test, result)
        )

        test_passed = (
            status_correct and special_correct
        )

        print("\nSPECIAL CHECK:")
        print(special_message)

        if test_passed:

            passed += 1

            print("\nTEST RESULT: PASSED")

        else:

            failed += 1

            print("\nTEST RESULT: FAILED")

            print(
                "Expected success:",
                test["expected_success"]
            )

            print(
                "Actual success:",
                result["success"]
            )

    # --------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------

    total = len(TEST_CASES)

    print("\n")
    print("#" * 65)
    print("V5 FINAL TEST REPORT")
    print("#" * 65)

    print("Total tests:", total)
    print("Passed:", passed)
    print("Failed:", failed)

    if failed == 0:

        print("\nRESULT: ALL TESTS PASSED")

    else:

        print("\nRESULT: SOME TESTS FAILED")

    print("#" * 65)


if __name__ == "__main__":

    main()
