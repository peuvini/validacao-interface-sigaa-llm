
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models.chat_models import BaseChatModel

from src.zero_shot import ZeroShot


class COT(ZeroShot):
    """Structured reasoning strategy for visual accessibility evaluation."""

    def __init__(self, model: BaseChatModel):
        super().__init__(model)

        self.prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """
                You are a visual accessibility assistant.

                Your task is to analyze the provided
                screenshot and identify potential
                accessibility violations according
                to eMAG guidelines.

                STRICT RULES:

                1. Use only the information visible
                   in the provided screenshot.

                2. Do not access or infer HTML, DOM,
                   CSS, ARIA, or hidden interactions.

                3. Do not invent accessibility issues
                   that cannot be visually identified.

                4. When visual evidence is insufficient,
                   report NOT_VERIFIABLE.

                5. Every identified issue must be
                   supported by visible evidence.
                """
            ),
            (
                "human",
                """
                Analyze the provided screenshot.

                Accessibility criterion:
                {criterion}

                Follow this evaluation procedure:

                Step 1 - Element identification:
                Identify visible interface elements
                relevant to the criterion.

                Step 2 - Visual inspection:
                Examine the observable visual
                characteristics of those elements.

                Step 3 - Criterion assessment:
                Compare the observations with the
                specified accessibility requirement.

                Step 4 - Evidence verification:
                Verify that each reported issue is
                supported by visible evidence.

                Step 5 - Final evaluation:
                Provide the final assessment.

                Return a concise report containing:

                - Criterion
                - Verdict: PASS, FAIL, or NOT_VERIFIABLE
                - Affected elements
                - Visual evidence
                - Explanation

                Always provide a final assessment.
                Do not return an empty response.
                """
            )
        ])
