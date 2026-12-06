import os
from dotenv import load_dotenv
load_dotenv()
import mimetypes
from pathlib import Path
import base64

from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.language_models.chat_models import BaseChatModel

class ZeroShot:
    def __init__(self, model: BaseChatModel):
        self.model = model

        self.prompt = ChatPromptTemplate([
                    ("system",
                    """
                        You are a visual accessibility assistant
                        Your task is to analyse the provided screenshot and check for violations of eMAG standards.
                        
                        STRICTED RULES - you must follow exactly:
                        1. You don't need to acess HTML, DOM, CSS, ARIA, or hidden interactions.
                        2. Do not create issues or features that cannot be identified visually.
                        3. When there is insufficient visual evidence, state that it is not possible to determine the outcome
                        4. For each problem identified, specify the affected element and describe the visual evidence that supports your assessment.
                    """),
                    ("human", 
                    """
                        Analyze this interface screenshot.

                        Evaluate the following accessibility criterion:

                        {criterion}

                        Identify potential accessibility problems 
                        and explain the visible evidence.
                    """,)
            ]
        )

    def invoke(self, screenshot: str, criterion: str):
        messages = self.prompt.format_messages(
            criterion=criterion
        )

        image_path = Path(screenshot)

        # Convert image into base64
        mime_type, _ = mimetypes.guess_type(image_path)
        mime_type = mime_type or "image/png"

        image_base64 = base64.b64encode(
            image_path.read_bytes()
        ).decode("utf-8")

        # add image to human message
        human_message = messages[-1]

        messages[-1] = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": human_message.content
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": 
                            f"data:{mime_type};base64,{image_base64}"
                    }
                }
            ]
        )

        response = self.model.invoke(messages)

        print("Content:", repr(response.content))
        print("Additional kwargs:", response.additional_kwargs)
        print("Response metadata:", response.response_metadata)
        print("Usage metadata:", response.usage_metadata)

        return response.content