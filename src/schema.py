from parse import Parser
from typing import Dict
from pathlib import Path
import json
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FUNCTIONS_FILE = str(PROJECT_ROOT / "data" / "input" / "functions_definition.json")

def schema(parser: Parser) -> Dict:
    function_call_schema = {
        "anyOf": []
    }

    for function in parser.functions:
        parameter_properties = {
            name: {"type": definition.type}
            for name, definition in function.parameters.items()
        }
        required_parameters = [
            name
            for name in function.parameters
        ]

        sinlge_function_schema = {
            "type": "object",
            "properties": {
                "name": {"const": function.name},
                "parameters": {
                    "type": "object",
                    "properties": parameter_properties,
                    "required": required_parameters,
                    "additionalProperties": False
                }
            },
            "required": ["name", "parameters"],
            "additionalProperties": False
        }
        function_call_schema["anyOf"].append(sinlge_function_schema)

    return function_call_schema


if __name__ == "__main__":
    parser = Parser()

    try:
        parser.load_function_def(FUNCTIONS_FILE)
        result = schema(parser)
        print(json.dumps(result, indent=4))

    except Exception as e:
        print(f"Error: {e}")
