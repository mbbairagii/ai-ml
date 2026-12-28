from llm import ask

while True:

    question = input("You: ")

    if question.lower() == "exit":
        break

    answer = ask(question)

    print("AI:", answer)


#You now have a basic LLM-powered application. It does not have memory, tools or autonomous decision-making yet.