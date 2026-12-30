from pathlib import Path
from src.parse import Parser
from src.errors import DefLoadError
from typing import List
from src.models import Output
from llm_sdk import Small_LLM_Model
import json
import textwrap
from src.state_machine import StateMachine, States

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FUNCTIONS_FILE = str(PROJECT_ROOT / "data" / "input" / "functions_definition.json")
PROMPTS_FILE = str(PROJECT_ROOT / "data" / "input" / "function_calling_tests.json")
OUTPUT_FILE = str(PROJECT_ROOT / "data" / "output" / "function_calls.json")

EOS_TOKEN_ID = 151645


def main() -> None:
    parser = Parser()
    llm = Small_LLM_Model()
    output: List[Output] = []
    
    try:
        parser.load_function_def(FUNCTIONS_FILE)
        parser.load_prompts(PROMPTS_FILE)

        parser.build_schema()
        schema = parser.schema
        functions = json.dumps(
            [function.model_dump() for function in parser.functions],
            indent=2
        )
        with open(llm.get_path_to_vocab_file(), "r", encoding="utf-8") as f:
            vocab = json.load(f)
        
        id_to_token = {
            token_id: token
            for token, token_id in vocab.items()
        }
        for prompt in parser.prompts:
            
            prompt_text = textwrap.dedent(f"""
            You are a function-calling assistant.
            Select the function that best matches the user's request.
            Extract the required arguments.
            Available functions:
            {functions}
            User request:
            {prompt.prompt}
            Return exactly one JSON object with the keys "name" and "parameters".
            JSON response:
            """).strip()
            
            input_ids = llm.encode(prompt_text)[0].tolist()
            machine = StateMachine(schema, llm, id_to_token)
            machine.run(input_ids)
            if machine.selected_function is None:
                raise ValueError("No function was selected by the state machine")

            function_name = machine.selected_function["properties"]["name"]["const"]

            result = Output(
                prompt=prompt.prompt,
                name=function_name,
                parameters=machine.generated_parameters
            )

            output.append(result)
        parser.write_output(
            [item.model_dump() for item in output],
            OUTPUT_FILE
        )

    except DefLoadError as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
