from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id = "deepseek-ai/DeepSeek-V3.2",
    task= "text-generation"
)

model = ChatHuggingFace(llm = llm)

#1 prompt -> detailed report
template1 = PromptTemplate(
    template = "Generate a detailed report about the following topic:\n\n{topic}",
    input_variables = ["topic"]
)

#2 prompt -> summary
template2 = PromptTemplate(
    template = "Summarize the following report in a concise manner:\n\n{text}",
    input_variables = ["text"]
)   

prompt1 = template1.invoke({"topic":"black holes"})
result = model.invoke(prompt1)

prompt2 = template2.invoke({"text": result.content})
result1 = model.invoke(prompt2)

print(result1)