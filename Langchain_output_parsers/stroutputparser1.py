from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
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

parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser

result= chain.invoke({"topic":"black holes"})
print(result)