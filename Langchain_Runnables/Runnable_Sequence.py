from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnableParallel
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id = "deepseek-ai/DeepSeek-V3.2",
    task= "text-generation"
)

prompt = PromptTemplate(
    template = "Write a joke about{topic}",
    input_variables = ["topic"]
)

model = ChatHuggingFace(llm = llm)

parser = StrOutputParser()

chain  = RunnableSequence(prompt, model, parser)

print(chain.invoke({"topic":"dogs"}))