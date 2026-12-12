
from tools import calculator

test_cases = [
    "10 + 5",
    "100 / 0",
    "__import__('os').system('dir')",
    "2 ** 100",
    "10 * 20",
    "abc + 10",
]

for expression in test_cases:
    print("\nExpression:", expression)

    try:
        result = calculator.invoke({"expression": expression})
        print("Result:", result)
    except Exception as error:
        print("Error:", error)
