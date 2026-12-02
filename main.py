from langchain_openai import ChatOpenAI

from src.zero_shot import ZeroShot
from src.chain_of_thought import COT

model = ChatOpenAI(
    model="gpt-4o",
    temperature=0
)

# zero_shot = ZeroShot(model)

# result = zero_shot.invoke(
cot = COT(model)

result = cot.invoke(
    screenshot="",
    criterion=""
)

print(result)