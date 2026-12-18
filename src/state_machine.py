from enum import Enum, auto
from typing import Dict, Any, List

class States(Enum):
    START_OBJECT = auto()
    EXPECTED_NAME_KEY = auto()
    EXPECTED_FUNCTION_NAME = auto()
    EXPECTED_PARAMETER_KEY = auto()
    PARAMETERS_START_OBJECT = auto()
    EXPECTED_PARAMETER_VALUE = auto()
    PARAMETERS_END_OBJECT = auto()
    END_OBJECT = auto()


class StateMachine:
    def __init__(self, schema: Dict[str, Any], llm: Small_LLM_Model) -> None:
        self.schema = schema
        self.llm = llm
        self.state: States = States.START_OBJECT
        self.selected_function: Dict[str, Any] | None = None
        self.current_parameter: str | None = None
        self.generated_parameters: Dict[str, Any] = {}
        self.generated_token_ids: List[int] = []

    def is_valid_token(self, token_id: int) -> bool:
        current_sequence: str = self.llm.decode(
            self.generated_token_ids + [token_id])
        if self.state == States.START_OBJECT and current_sequence.startswith("{"):
            return True
        else:
            return False
