from src.models import Prompt, Function, Output
from pydantic import ValidationError
import json
import os
from src.errors import DefLoadError
from typing import Dict, Union, List, Any


class Parser:
    def __init__(self) -> None:
        self.functions: List[Function] = []
        self.prompts: List[Prompt] = []

    def load_function_def(self, file_path: str) -> None:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for function in data:
                new = Function.model_validate(function)
                self.functions.append(new)

        except FileNotFoundError:
            raise DefLoadError(f"Error: functions definition file not found")
        except json.JSONDecodeError as e:
            raise DefLoadError(f"Error: {e}")
        except ValidationError as e:
            raise DefLoadError(f"Error: {e}")
        except Exception as e:
            raise DefLoadError(f"Error: {e}")

    def load_prompts(self, file_path: str) -> None:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for prompt in data:
                new = Prompt.model_validate(prompt)
                self.prompts.append(new)

        except FileNotFoundError:
            raise DefLoadError(f"Error: function callin tests file not found")
        except json.JSONDecodeError as e:
            raise DefLoadError(f"Error: {e}")
        except Exception as e:
            raise DefLoadError(f"Error: {e}")

    def write_output(self, output: List[Dict[str, Any]], output_path: str) -> None:
        try:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(output, f, indent=2)
        except OSError as e:
            raise DefLoadError(f"Error: {e}")
        except Exception as e:
            raise DefLoadError(f"Error: {e}")
