"""Optional LLM-as-judge scorer for answer correctness."""

from chatwithtender.llm.base import LLMClient
from chatwithtender.llm.prompts import JUDGE_PROMPT


def judge_answer(
    question: str,
    answer: str,
    expected_keywords: list[str],
    llm: LLMClient,
) -> tuple[bool, str]:
    """Use an LLM to grade an answer against expected keywords."""
    user_prompt = (
        f"Question: {question}\n"
        f"Expected key facts: {', '.join(expected_keywords)}\n"
        f"Model answer: {answer}"
    )
    res = llm.generate_json(system_prompt=JUDGE_PROMPT, user_prompt=user_prompt, max_tokens=200)
    return bool(res.get("correct", False)), str(res.get("reason", ""))
