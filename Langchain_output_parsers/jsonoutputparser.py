from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id = "deepseek-ai/DeepSeek-V3.2",
    task= "text-generation"
)

model = ChatHuggingFace(llm = llm)

parser  = JsonOutputParser()

template = PromptTemplate(
    template = "Give me name, age and city of {fictional_character} \n {format_instructions}.",
    input_variables= ["fictional_character"],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)
"""
name = input("Enter a name: ")
prompt = template.format(name=name)
result = model.invoke(prompt, max_new_tokens=100)
"""
chain = template | model | parser
result = chain.invoke({"fictional_character":"Goku"})
#final_result = parser.parse(result.content)
print(result)
print(result["name"])
print(result["age"])
print(result["city"])