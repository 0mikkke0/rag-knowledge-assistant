import requests
import re


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "gemma3:1b"


def generate_answer(query, context):

    prompt = f"""
You are a question-answering assistant for a document search system.

Answer the QUESTION using ONLY the CONTEXT below.

IMPORTANT RULES:
- Find the exact information in the CONTEXT that answers the question.
- Do not answer using general knowledge.
- Do not discuss unrelated information.
- Do not repeat the context unnecessarily.
- Give a short, direct answer.
- Use complete sentences.
- Do not add information that is not in the CONTEXT.
- Make sure parentheses are correctly balanced.
- If the answer is not clearly present in the CONTEXT, say:
"I couldn't find the answer in the provided documents."

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0
            }
        },
        timeout=120
    )

    response.raise_for_status()

    answer = response.json()["response"].strip()

    # -----------------------------------------
    # Clean common formatting mistakes
    # -----------------------------------------

    # Fix double closing parentheses
    answer = answer.replace("IR))", "IR)")
    answer = answer.replace("NLG))", "NLG)")

    # Fix missing closing parentheses
    answer = answer.replace(
        "Information Retrieval (IR",
        "Information Retrieval (IR)"
    )

    answer = answer.replace(
        "Natural Language Generation (NLG",
        "Natural Language Generation (NLG)"
    )

    # Remove accidental surrounding quotation marks
    if answer.startswith('"') and answer.endswith('"'):
        answer = answer[1:-1].strip()

    # Remove duplicate spaces
    answer = re.sub(r"\s+", " ", answer)

    # Add final punctuation if needed
    if answer and answer[-1] not in ".!?":
        answer += "."

    return answer


if __name__ == "__main__":

    test_context = """
    Retrieval-Augmented Generation (RAG) models are built by
    integrating two core components of NLP:
    Information Retrieval (IR) and Natural Language Generation (NLG).
    """

    test_query = "What are the two main components of a RAG model?"

    answer = generate_answer(
        test_query,
        test_context
    )

    print("\nANSWER:\n")
    print(answer)