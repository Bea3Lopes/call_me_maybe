from llm_sdk import Small_LLM_Model
from parse import Prompt

def tokenization(data: str) -> None:
    encoded_data = llm.encode(data)
    print(encoded_data.shape)
    decoded_data = llm.decode(encoded_data)
    print(decoded_data)
    for token_id in encoded_data[0]:
        print(token_id)


if __name__ == "__main__":
    llm = Small_LLM_Model()
    tokenization("Hello world!")
