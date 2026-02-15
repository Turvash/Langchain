from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnableParallel
from dotenv import load_dotenv

load_dotenv()

llm1 = HuggingFaceEndpoint(
    repo_id = "deepseek-ai/DeepSeek-V3.2",
    task= "text-generation"
)
"""
llm2 = HuggingFaceEndpoint(
    repo_id = "meta-llama/Llama-2-7b-chat-hf",
    task= "text-generation"
)
"""
prompt1 = PromptTemplate(
    template="Generate a short and simple notes from the given text:\n\n{text}",
    input_variables=["text"]
)

prompt2 = PromptTemplate(
    template = "Generate 5 questions from the following notes:\n\n{text}",
    input_variables=["text"]
)

prompt3 = PromptTemplate(
    template = "Merge the provided notes and quiz into a single document:\n\n text -> {text} and quiz -> {quiz}",
    input_variables=["text", "quiz"]
)

parser = StrOutputParser()
model1 = ChatHuggingFace(llm = llm1)
#model2 = ChatHuggingFace(llm = llm2)

parallel_chain = RunnableParallel({
    "text": prompt1 | model1 | parser,
    "quiz" : prompt2 | model1 | parser
})

merg_chain = prompt3 | model1 | parser

chain = parallel_chain | merg_chain

text = """
LangChain is an open-source framework designed to simplify the development of applications that utilize large language models (LLMs). It provides a modular and flexible architecture that allows developers to easily integrate various components such as prompt templates, memory management, and chains of operations. LangChain supports multiple LLM providers, enabling users to switch between different models seamlessly. The framework is particularly useful for building complex applications like chatbots, question-answering systems, and content generation tools, as it streamlines the process of managing interactions with LLMs and enhances the overall development experience.
"""

result = chain.invoke({"text":text})
print(result)

print("\n\n\n")
chain.get_graph().print_ascii()