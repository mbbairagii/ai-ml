from llm import ask

# Define system instructions for different personalities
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

# Keep the conversation running
while True:
    question = input("You: ")

    # Exit the chatbot
    if question.lower() == "exit":
        break

    # Send the prompt along with the selected personality
    answer = ask(
        question,
        system_instruction=system_instruction
    )

    print("AI:", answer)