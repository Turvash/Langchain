from langchain_core.prompts import ChatPromptTemplate

chat_template = ChatPromptTemplate([
    ("system", "You are a helpful {domain} expert."),
    ("human", "explain {topic}")
])

prompt = chat_template.invoke({"domain": "F1", "topic":"DRS"})

print(prompt)
