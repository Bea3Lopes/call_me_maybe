from pathlib import Path
from src.parse import Parser
from src.errors import DefLoadError
from typing import Dict, List, Any
from src.models import Output
from llm_sdk import Small_LLM_Model
import json
import textwrap
from src.state_machine import StateMachine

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

        functions = json.dumps(
            [function.model_dump() for function in parser.functions],
            indent=2
        )
        print(parser.functions[0].model_dump())
        for prompt in parser.prompts:
            prompt_text = textwrap.dedent(f"""
            You are a function-calling assistant.
            Select the function that best matches the user's request.
            Extract the required arguments.
            Available functions:
            {functions}
            User request:
            {prompt.prompt}
            Return exactly one JSON object with the keys "function_name" and "arguments".
            JSON response:
            """).strip()
            encoded = llm.encode(prompt_text)
            input_ids = encoded[0].tolist()
            generated_tokens = []
            i = range(100)
            for x in i:
                logits = llm.get_logits_from_input_ids(input_ids)

                next_token_id = logits.index(max(logits))

                if next_token_id == 151645:
                    print("EOS token reached")
                    break

                generated_tokens.append(next_token_id)
                input_ids.append(next_token_id)


            if x == 30:
                print("token limit reached")
            print(f"Number tokens generated: {len(generated_tokens)} ")
            response = llm.decode(generated_tokens)
            print(response)

            """output.append(result)
        
        parser.write_output(output, OUTPUT_FILE)"""

    except DefLoadError as e:
        print(f"Error: {e}")

def is_valid_function_prefix(
    prefix: str,
    function_names: List[str]
) -> bool:
    return any(
        name.startswith(prefix)
        for name in function_names
    )

def is_valid_function_token(
    prefix_token_ids: List[int],
    candidate_token_id: int,
    function_names: List[str]
) -> bool:
    candidate_text = llm.decode(
        prefix_token_ids + [candidate_token_id]
    )
    return any(
        name.startswith(candidate_text)
        for name in function_names
    )

if __name__ == "__main__":
    '''parser=Parser()'''
    llm = Small_LLM_Model()
    schema: dict = {}
    machine = StateMachine(schema, llm)
    print(machine.is_valid_token(90))
    print(machine.is_valid_token(1))
'''    parser.load_function_def(FUNCTIONS_FILE)
    vocab_path = llm.get_path_to_vocab_file()
    print(vocab_path)

    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    id_to_token = {
        token_id: token
        for token, token_id in vocab.items()
    }
    prefix = [8822]
    function_names = [
        function.name for function in parser.functions
    ]

    print(is_valid_function_token(prefix, 2891, function_names))
    print(is_valid_function_token(prefix, 75198, function_names))
    print(is_valid_function_token(prefix, 32964, function_names))'''
