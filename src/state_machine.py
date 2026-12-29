from enum import Enum, auto
from typing import Dict, Any, List
from llm_sdk import Small_LLM_Model


class States(Enum):
    START_OBJECT = auto()
    EXPECTED_NAME_KEY = auto()
    EXPECTED_FUNCTION_NAME = auto()
    EXPECTED_PARAMETERS_KEY = auto()
    PARAMETERS_START_OBJECT = auto()
    EXPECTED_PARAMETER_KEY = auto()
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
        self.current_state_token_ids: List[int] = []
        self.state_expectations: Dict[States, Any] = {
            States.START_OBJECT: "{",
            States.EXPECTED_NAME_KEY: '"name":',
            States.EXPECTED_FUNCTION_NAME: None,
            States.EXPECTED_PARAMETERS_KEY: ',"parameters":',
            States.PARAMETERS_START_OBJECT: "{",
            States.EXPECTED_PARAMETER_KEY: None,
            States.EXPECTED_PARAMETER_VALUE: None,
            States.PARAMETERS_END_OBJECT: "}",
            States.END_OBJECT: "}"
        }
    def allowed_values(self) -> Any:
        if self.state == States.EXPECTED_FUNCTION_NAME:
            return[
                function["properties"]["name"]["const"]
                for function in self.schema["anyOf"]
            ]
        if self.state == States.EXPECTED_PARAMETER_KEY:
            return self.selected_function["properties"]["parameters"]["properties"]
        if self.state == States.EXPECTED_PARAMETER_VALUE:
            return self.selected_function["properties"]["parameters"]["properties"][
            self.current_parameter
        ]["type"]
        return self.state_expectations[self.state]

    def is_state_complete(self) -> bool:
        content = self.llm.decode(self.current_state_token_ids)
        if self.state == States.EXPECTED_FUNCTION_NAME or self.state == States.EXPECTED_PARAMETER_KEY:
            return content in self.allowed_values()

        if self.state == States.EXPECTED_PARAMETER_VALUE:
            return (content == self.allowed_values())
        else:
            return content == self.state_expectations[self.state]

    def run(self, input_ids: List[int]) -> None:
        while (True):
            model_input: List[int] = (
                input_ids
                + self.generated_token_ids
                + self.current_state_token_ids
            )
            logits: list[float] = self.llm.get_logits_from_input_ids(model_input)
            highest_logit: tuple[int, float] | None = None

            for token_id, logit in enumerate(logits):
                if self.is_valid_token(token_id):
                    if not highest_logit or logit > highest_logit[1]:
                        highest_logit = (token_id, logit)
            
            if highest_logit is None:
                raise ValueError("No valid token was found for the current state")

            self.current_state_token_ids.extend(highest_logit[0])
            if self.is_state_complete():
                self.generated_token_ids.extend(self.current_state_token_ids)
                self.current_state_token_ids = []
                self.state_transition()

    def state_transition(self) -> None:
        generated_text: str = self.llm.decode(self.generated_token_ids)
        if self.state == States.START_OBJECT:
            self.state = States.EXPECTED_NAME_KEY
        elif self.state == States.EXPECTED_NAME_KEY:
            self.state = States.EXPECTED_FUNCTION_NAME
        elif self.state == States.EXPECTED_FUNCTION_NAME:
            self.state = States.EXPECTED_PARAMETERS_KEY
        elif self.state == States.EXPECTED_PARAMETERS_KEY:
            self.state = States.PARAMETERS_START_OBJECT
        elif self.state == States.PARAMETERS_START_OBJECT:
            self.state = States.EXPECTED_PARAMETER_KEY
        elif self.state == States.EXPECTED_PARAMETER_KEY:
            self.state = States.EXPECTED_PARAMETER_VALUE
        elif self.state == States.EXPECTED_PARAMETER_VALUE:
            self.state = States.PARAMETERS_END_OBJECT
        elif self.state == States.PARAMETERS_END_OBJECT:
            self.state = States.END_OBJECT


    def is_valid_token(self, token_id: int) -> bool:
        current_sequence: str = self.llm.decode(
            self.current_state_token_ids + [token_id])
        expected: Any = self.allowed_values()
        if isinstance(expected, str):
            return expected.startswith(current_sequence)
        elif self.state == States.EXPECTED_PARAMETER_VALUE:
            something
        else:
            for thing in expected:
                if thing.startswith(current_sequence):
                    return True
        return False