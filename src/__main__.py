from pathlib import Path
from parse import Parser
from errors import DefLoadError
from typing import Dict, List, Any
from models import Output

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FUNCTIONS_FILE = str(PROJECT_ROOT / "data" / "input" / "functions_definition.json")
PROMPTS_FILE = str(PROJECT_ROOT / "data" / "input" / "function_calling_tests.json")
OUTPUT_FILE = str(PROJECT_ROOT / "data" / "output" / "function_calls.json")

def main() -> None:
    parser = Parser()
    try:
        parser.load_function_def(FUNCTIONS_FILE)
        parser.load_prompts(PROMPTS_FILE)

        print(parser.functions)
        print(parser.prompts)

        output: List[Output] = [
        {
            "prompt": "What is the sum of 2 and 3?",
            "name": "fn_add_numbers",
            "parameters": {"a": 2.0, "b": 3.0}
        },
        {
            "prompt": "Reverse the string 'hello'",
            "name": "fn_reverse_string",
            "parameters": {"s": "hello"}
        }
        ]

        parser.write_output(output, OUTPUT_FILE)

    except DefLoadError as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
