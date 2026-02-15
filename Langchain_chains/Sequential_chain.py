from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.output_parsers import JsonOutputParser
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id = "deepseek-ai/DeepSeek-V3.2",
    task= "text-generation"
)

#parser = JsonOutputParser()

prompt1 = PromptTemplate(
    template = "Generate a detailed report about the following topic:\n\n{topic}.",
    input_variables = ["topic"]
    
)

prompt2 = PromptTemplate(
    template= "Summarize the following report in 5 points:\n\n{text}.",
    input_variables=["text"]
)
parser = StrOutputParser()
model = ChatHuggingFace(llm = llm)
"""
topic = "black_holes"
prompt = template.format(topic = topic)
result = model.invoke(prompt)
final_result = parser.parse(result.content)
"""


chain = prompt1 | model | parser | prompt2 | model | parser

result = chain.invoke({"topic":"black_holes"})

print(result)