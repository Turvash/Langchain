from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnableParallel
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda

load_dotenv()

def wordcount(text):
    return len(text.split())

llm = HuggingFaceEndpoint(
    repo_id = "deepseek-ai/DeepSeek-V3.2",
    task= "text-generation"
)

Prompt = PromptTemplate(
    template = "Write a joke about{topic}",
    input_variables = ["topic"]
)

model = ChatHuggingFace(llm = llm)

parser = StrOutputParser()

joke_chain  = RunnableSequence(Prompt, model, parser)

parallel_chain = RunnableParallel({
    "joke": RunnablePassthrough(),
    "length": RunnableLambda(wordcount)
})

final_chain = RunnableSequence(joke_chain, parallel_chain)

result = final_chain.invoke({"topic":"dogs"})
print(result)