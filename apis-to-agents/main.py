from llm import ask
from google.genai import types

# Define different AI personalities
personalities = {
    "1": "You are a Python tutor. Explain concepts simply with examples.",
    "2": "You are a movie critic. Analyse storytelling, cinematography and characters.",
    "3": "You are a technical interviewer. Ask one question at a time."
}

# Display available personalities
print("Choose a personality:")
print("1. Python Tutor")
print("2. Movie Critic")
print("3. Interviewer")

choice = input("Enter your choice: ")

# Get the selected system instruction
system_instruction = personalities.get(choice)

# Store the entire conversation
history = []

# Initialize session token counters
total_input = 0
total_output = 0
total_tokens = 0

while True:

    question = input("You: ")

    # Exit the chatbot
    if question.lower() == "exit":
        break

    # Clear conversation memory
    if question.lower() == "clear":
        history.clear()
        print("Conversation memory cleared.")
        continue

    # Add the user's message to conversation history
    history.append(
        types.Content(
            role="user",
            parts=[types.Part(text=question)]
        )
    )

    # Send the entire conversation to Gemini
    response = ask(
        history,
        system_instruction=system_instruction
    )

    # Handle failed requests
    if "error" in response:
        print("Error:", response["error"])

        # Remove the unsuccessful user message
        history.pop()
        continue

    # Update running token totals
    total_input += response["input_tokens"]
    total_output += response["output_tokens"]
    total_tokens += response["total_tokens"]

    # Check whether the model returned a message
    if response["content"] is None:
        history.pop()
        print("AI: No response generated.")
        continue

    # Store the original model response in history
    history.append(response["content"])

    # Display the generated answer
    print("AI:", response["text"])

    # Display current request usage
    print("\n--- Current Request ---")
    print("Input tokens:", response["input_tokens"])
    print("Output tokens:", response["output_tokens"])
    print("Total tokens:", response["total_tokens"])

    # Display cumulative session usage
    print("\n--- Session Usage ---")
    print("Total input tokens:", total_input)
    print("Total output tokens:", total_output)
    print("Total tokens:", total_tokens)
    print()