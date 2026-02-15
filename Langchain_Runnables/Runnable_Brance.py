from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnableParallel
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda, RunnableBranch

load_dotenv()

def wordcount(text):
    return len(text.split())

llm = HuggingFaceEndpoint(
    repo_id = "deepseek-ai/DeepSeek-V3.2",
    task= "text-generation"
)

Prompt1 = PromptTemplate(
    template = "Write a detailed report about a topic {topic}",
    input_variables = ["topic"]
)

Prompt2 = PromptTemplate(
    template = "Write a concise summary about a topic {topic}",
    input_variables = ["topic"]
)

model = ChatHuggingFace(llm = llm)

parser = StrOutputParser()

report_chain  = RunnableSequence(Prompt1, model, parser)

branch_chain = RunnableBranch(
    (lambda x:len(x.split()) > 50, RunnableSequence(Prompt2, model, parser)),
    RunnablePassthrough()
)

final_chain = RunnableSequence(report_chain, branch_chain)

result = final_chain.invoke({"topic":"Artificial Intelligence"})

print(result)