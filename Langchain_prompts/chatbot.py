from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id = "meta-llama/Llama-3.1-8B-Instruct",
    task= "text-generation"
)

model = ChatHuggingFace(llm = llm, max_new_tokens=512)
chat_history = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="Hello, who is Max Verstappen?")
]

while True:
    user_input = input("User: ")
    chat_history.append(HumanMessage(user_input))
    if user_input == "exit":
        break
    response = model.invoke(chat_history)
    chat_history.append(AIMessage(response.content))
    print("Bot: ",response.content)
print("Chat Ended.", chat_history)
