from enum import Enum, auto
from typing import Dict, Any, List
from llm_sdk import Small_LLM_Model
import re
import json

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
    DONE = auto()


class StateMachine:
    def __init__(self, schema: Dict[str, Any], llm: Small_LLM_Model, id_to_token: Dict[int, str]) -> None:
        self.schema = schema
        self.llm = llm
        self.id_to_token = id_to_token
        self.decoded_tokens = {
            token_id: self.llm.decode([token_id])
            for token_id in self.id_to_token
        }
        self.state: States = States.START_OBJECT
        self.selected_function: Dict[str, Any] | None = None
        self.current_parameter: str | None = None
        self.completed_parameters: List[str] = []
        self.generated_parameters: Dict[str, Any] = {}
        self.separator_use: bool = False
        self.generated_token_ids: List[int] = []
        self.current_state_token_ids: List[int] = []
        self.state_expectations: Dict[States, Any] = {
            States.START_OBJECT: "{",
            States.EXPECTED_NAME_KEY: '"name":"',
            States.EXPECTED_FUNCTION_NAME: None,
            States.EXPECTED_PARAMETERS_KEY: ',"parameters":',
            States.PARAMETERS_START_OBJECT: "{",
            States.EXPECTED_PARAMETER_KEY: None,
            States.EXPECTED_PARAMETER_VALUE: None,
            States.PARAMETERS_END_OBJECT: "}",
            States.END_OBJECT: "}"
        }

    def get_candidates_from_allowed_values(self, allowed_values: List[str]) -> List[int]:
        candidates = set()

        for value in allowed_values:
            encoded = self.llm.encode(value)[0].tolist()

            prefix_length = len(self.current_state_token_ids)

            if encoded[:prefix_length] == self.current_state_token_ids:
                if len(encoded) > prefix_length:
                    candidates.add(encoded[prefix_length])

        return list(candidates)

    def get_candidate_tokens(self) -> List[int]:
        """Return tokens that can continue the current state."""
        candidates: List[int] = []

        fixed_states = {
            States.START_OBJECT,
            States.EXPECTED_NAME_KEY,
            States.EXPECTED_PARAMETERS_KEY,
            States.PARAMETERS_START_OBJECT,
            States.PARAMETERS_END_OBJECT,
            States.END_OBJECT
        }

        if self.state in fixed_states:
            expected = self.allowed_values()
            current_text = self.llm.decode(self.current_state_token_ids)

            for token_id, token in self.id_to_token.items():
                candidate_text = self.llm.decode(
                    self.current_state_token_ids + [token_id]
                )

                if expected.startswith(candidate_text):
                    candidates.append(token_id)

            return candidates

        if self.state == States.EXPECTED_FUNCTION_NAME:
            function_names = [
                function["properties"]["name"]["const"] + '"'
                for function in self.schema["anyOf"]
            ]

            current_text = self.llm.decode(self.current_state_token_ids)

            for token_id in self.id_to_token:
                candidate_text = self.llm.decode(
                    self.current_state_token_ids + [token_id]
                )

                if any(
                    name.startswith(candidate_text)
                    for name in function_names
                ):
                    candidates.append(token_id)

            return candidates

        if self.state == States.EXPECTED_PARAMETER_KEY:
            return self.get_candidates_from_allowed_values(
                self.allowed_values()
            )

        if self.state == States.EXPECTED_PARAMETER_VALUE:
            return [
                token_id
                for token_id in self.id_to_token
                if self.is_valid_token(token_id)
            ]

        # Keep the existing behaviour for the other states for now.
        return list(self.id_to_token.keys())

    def allowed_values(self) -> Any:
        if self.state == States.EXPECTED_FUNCTION_NAME:
            return [
                function["properties"]["name"]["const"] + '"'
                for function in self.schema["anyOf"]
            ]
        if self.state == States.EXPECTED_PARAMETER_KEY:
            parameters = self.selected_function["properties"]["parameters"]["properties"]
            values = []
            for parameter_name in parameters:
                prefix = (
                    ""
                    if not self.completed_parameters or self.separator_use
                    else ","
                )
                values.append(f'{prefix}"{parameter_name}":')
            return values

        if self.state == States.EXPECTED_PARAMETER_VALUE:
            return self.selected_function["properties"]["parameters"]["properties"][
                self.current_parameter
            ]["type"]

        return self.state_expectations[self.state]

    def is_string_complete(self, text: str) -> bool:
        if not text.endswith('"'):
            return False
        count: int = 0
        for value in reversed(text[:-1]):
            if value != "\\":
                break
            count += 1

        return count % 2 == 0

    def is_state_complete(self) -> bool:
        content = self.llm.decode(self.current_state_token_ids)
        if self.state == States.EXPECTED_FUNCTION_NAME:
            return content in self.allowed_values()
        
        if self.state == States.EXPECTED_PARAMETER_KEY:
            return content in self.allowed_values()

        if self.state == States.EXPECTED_PARAMETER_VALUE:
            if not self.current_state_token_ids:
                return False
            content = self.llm.decode(self.current_state_token_ids)

            if not content.endswith((",", "}")):
                return False

            value_text = content[:-1]
            type_expected = self.allowed_values()
            if type_expected == "number":
                return self.is_valid_number(value_text)
            if type_expected == "string":
                try:
                    return isinstance(json.loads(value_text), str)
                except json.JSONDecodeError:
                    return False 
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

            candidates = self.get_candidate_tokens()
            
            for token_id in candidates:
                logit = logits[token_id]

                if not highest_logit or logit > highest_logit[1]:
                    highest_logit = (token_id, logit)

            if highest_logit is None:
                raise ValueError("No valid token was found for the current state")

            self.current_state_token_ids.append(highest_logit[0])
            if self.is_state_complete():
                self.generated_token_ids.extend(self.current_state_token_ids)
                self.state_transition()
                self.current_state_token_ids = []

            if self.state == States.DONE:
                break

    def state_transition(self) -> None:
        generated_text: str = self.llm.decode(self.current_state_token_ids)

        if self.state == States.START_OBJECT:
            self.state = States.EXPECTED_NAME_KEY

        elif self.state == States.EXPECTED_NAME_KEY:
            self.state = States.EXPECTED_FUNCTION_NAME

        elif self.state == States.EXPECTED_FUNCTION_NAME:
            function_name = generated_text[:-1]
            for function in self.schema["anyOf"]:
                if function["properties"]["name"]["const"] == function_name:
                    self.selected_function = function
                    break
            self.state = States.EXPECTED_PARAMETERS_KEY

        elif self.state == States.EXPECTED_PARAMETERS_KEY:
            self.state = States.PARAMETERS_START_OBJECT

        elif self.state == States.PARAMETERS_START_OBJECT:
            parameters = self.selected_function[
                "properties"
                ]["parameters"]["properties"]
            if parameters:
                self.state = States.EXPECTED_PARAMETER_KEY
            else:
                self.state = States.PARAMETERS_END_OBJECT

        elif self.state == States.EXPECTED_PARAMETER_KEY:
            text_parameter = generated_text.lstrip(",")
            self.current_parameter = json.loads(
                text_parameter[:-1]
            )
            self.separator_use = False
            self.state = States.EXPECTED_PARAMETER_VALUE

        elif self.state == States.EXPECTED_PARAMETER_VALUE:
            separator = generated_text[-1]
            value_text = generated_text[:-1]

            value = json.loads(value_text)
            self.generated_parameters[self.current_parameter] = value
            self.completed_parameters.append(self.current_parameter)
            if separator == ",":
                self.separator_use = True
                self.state = States.EXPECTED_PARAMETER_KEY
            else:
                self.state = States.END_OBJECT

        elif self.state == States.PARAMETERS_END_OBJECT:
            self.state = States.END_OBJECT

        elif self.state == States.END_OBJECT:
            self.state = States.DONE

    def is_valid_number(self, text: str) -> bool:
        try:
            value = json.loads(text)
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        except json.JSONDecodeError:
            return False

    def is_valid_number_prefix(self, text: str) -> bool:
        valids = r"-?(0|[1-9][0-9]*)(\.[0-9]*)?([eE][+-]?[0-9]*)?"
        return text == "-" or re.fullmatch(valids, text) is not None

    def is_valid_string_prefix(self, text: str) -> bool:
        if not text.startswith('"'):
            return False
        res: bool = False

        for index, value in enumerate(text[1:], start=1):
            if res:
                if value not in '"\\/bfnrtu':
                    return False
                res = False
            elif value == "\\":
                res = True
            elif value == '"':
                return index == len(text) - 1
            elif ord(value) < 32:
                return False
        return True

    def is_valid_token(self, token_id: int) -> bool:
        current_sequence: str = (
            self.llm.decode(self.current_state_token_ids)
            + self.decoded_tokens[token_id]
        )
        expected: Any = self.allowed_values()
        if isinstance(expected, str):
            if self.state != States.EXPECTED_PARAMETER_VALUE:
                return expected.startswith(current_sequence)
            if expected == "number":
                if current_sequence.endswith((",", "}")):
                    value = current_sequence[:-1]
                    if not self.is_valid_number(value):
                        return False
                else:
                    return self.is_valid_number_prefix(current_sequence)
            elif expected == "string":
                if current_sequence.endswith((",", "}")):
                    value = current_sequence[:-1]
                    if not self.is_string_complete(value):
                        return self.is_valid_string_prefix(current_sequence)
                    try:
                        json.loads(value)
                    except json.JSONDecodeError:
                        return False
                else:
                    return self.is_valid_string_prefix(current_sequence)
            properties = self.selected_function["properties"]["parameters"]["properties"]
            parameters_after_this = (
                len(properties) - len(self.completed_parameters) - 1
            )

            if current_sequence.endswith(","):
                return parameters_after_this > 0
            if current_sequence.endswith("}"):
                return parameters_after_this == 0

            return True

        return any(
            value.startswith(current_sequence)
            for value in expected
        )
