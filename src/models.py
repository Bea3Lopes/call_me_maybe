from pydantic import BaseModel, ConfigDict
from typing import Dict, Union

class Prompt(BaseModel):
    prompt: str

class Parameter(BaseModel):
    type: str

class Return(BaseModel):
    type: str

class Function(BaseModel):
    name: str
    description: str
    parameters: Dict[str, Parameter]
    returns: Return


class Output(BaseModel):
    prompt: str
    name: str
    parameters: Dict[str, Union[str, int, float]]

class FunctionCall(BaseModel):
    name: str
    parameters: Dict[str, Union[str, int, float]]
