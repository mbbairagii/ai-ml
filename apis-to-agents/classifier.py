from llm import ask
from prompts import CLASSIFIER_PROMPT

CATEGORIES = {
    "PAYMENT",
    "AUTHENTICATION",
    "TECHNICAL",
    "FEATURE_REQUEST",
    "OTHER"
}


def classify(ticket):

    prompt = CLASSIFIER_PROMPT.format(
        ticket=ticket
    )

    # Get the complete response dictionary
    response = ask(prompt, temperature=0.1)

    # Handle API errors
    if "error" in response:
        print(response["error"])
        return "ERROR"

    # Extract and clean the actual text
    result = (response.get("text") or "").strip().upper()

    # Validate the model's output
    if result not in CATEGORIES:
        return "INVALID"

    return result