import os
from dotenv import load_dotenv
load_dotenv()

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from zero_shot import ZeroShot

class COT(ZeroShot):
    """Chain of thought"""
    def __init__(self, model: ChatOpenAI):
        super().__init__(model)

        self.prompt = ChatPromptTemplate.from_messages([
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
                        Analyze the interface screenshot.

                        Evaluate the following accessibility criterion:

                        {criterion}

                        Follow these steps:

                        Step 1 - Element identification:
                        Identify visible interfaces elements relevant to the criterion

                        Step 2 - Visual inspection
                        Identify the observable visual characteristics of those elements.

                        Step 3 - Criterion assessment:
                        Compare the visual observations with
                        the specified accessibility requirement.
        
                        Step 4 - Evidence verification:
                        Check whether each reported violation is
                        supported by visible evidence.
        
                        Step 5 - Final evaluation:
                        Report the findings and the final verdict.

                        

                        Return an concise assessment containing:
                            - Criterion
                            - Verdict: PASS, FAIL or NOT_VERIFIABLE
                            - Affected elements
                            - Visual evidence
                            - Explanation
                    """,)
            ]
        )