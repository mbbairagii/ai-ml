from llm import ask

# Define AI personalities
personalities = {
    "1": "You are a Python tutor. Explain concepts simply with examples.",
    "2": "You are a movie critic. Analyse storytelling, cinematography and characters.",
    "3": "You are a technical interviewer. Ask one question at a time."
}

print("Choose a personality:")
print("1. Python Tutor")
print("2. Movie Critic")
print("3. Interviewer")

choice = input("Enter your choice: ")

# Get the selected personality
system_instruction = personalities.get(choice)

# Initialize session token counters
total_input = 0
total_output = 0
total_tokens = 0

while True:

    question = input("You: ")

    # Exit the chatbot
    if question.lower() == "exit":
        break

    # Send the request to Gemini
    response = ask(
        question,
        system_instruction=system_instruction
    )

    # Check whether the request failed
    if "error" in response:
        print("Error:", response["error"])
        continue

    # Update token counters for successful responses
    total_input += response["input_tokens"]
    total_output += response["output_tokens"]
    total_tokens += response["total_tokens"]

    # Display the generated answer
    print("AI:", response["text"])

    # Display current request usage
    print("\n--- Current Request ---")
    print("Input tokens:", response["input_tokens"])
    print("Output tokens:", response["output_tokens"])
    print("Total tokens:", response["total_tokens"])

    # Display cumulative usage
    print("\n--- Session Usage ---")
    print("Total input tokens:", total_input)
    print("Total output tokens:", total_output)
    print("Total tokens:", total_tokens)
    print()