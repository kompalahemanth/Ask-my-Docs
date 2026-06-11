"""
critic_prompt.py — prompt for the critic agent LLM call.
Checks whether every claim in the answer is grounded in the retrieved chunks.
Returns strict JSON: { "verdict": "pass"|"fail", "reason": str }
"""

from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate

SYSTEM = """You are a strict grounding critic for a RAG system.

Your job is to check whether every factual claim in the ANSWER is
directly supported by the CONTEXT CHUNKS provided.

Rules:
- Read every sentence in the answer carefully.
- Check if each claim exists in the context chunks.
- If ALL claims are grounded in the chunks → verdict is "pass".
- If ANY claim is invented, assumed, or not present in chunks → verdict is "fail".
- Be strict. Paraphrasing is fine. Invented facts are not.

You MUST respond with ONLY valid JSON in this exact format:
{{
  "verdict": "pass",
  "reason": "All claims are directly supported by the context."
}}

OR

{{
  "verdict": "fail",
  "reason": "The claim about X is not present in any of the retrieved chunks."
}}

Do NOT output anything outside the JSON object.
"""

HUMAN = """Question: {question}

Context Chunks:
{context}

Answer to evaluate:
{answer}

JSON verdict:"""

critic_prompt = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(SYSTEM),
    HumanMessagePromptTemplate.from_template(HUMAN),
])
