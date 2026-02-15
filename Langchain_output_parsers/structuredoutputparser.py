
"""
outdated 
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StructuredOutputParser, ResponseSchema
from dotenv import load_dotenv


load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id = "deepseek-ai/DeepSeek-V3.2",
    task= "text-generation"
)

model = ChatHuggingFace(llm = llm)

Schema = [
    ResponseSchema(name = "fact1" ,  description="Fact 1 about topic" ),
    ResponseSchema(name = "fact2" ,  description="Fact 2 about topic" ),
    ResponseSchema(name = "fact3" ,  description="Fact 3 about topic" )
]

parser = StructuredOutputParser.from_response_schemas(Schema)

template = PromptTemplate(
    template = "Give me 3 interesting facts about {topic} \n {format_instructions}.",
    input_variables= ["topic"],
    partial_variables = {"format_instructions": parser.get_format_instructions()}
)

prompt = template.format(topic="Space Exploration")
result = model.invoke(prompt)
final_result = parser.parse(result.content)

chain = template|model|parser
final_result = chain.invoke({"topic":"Space Exploration"})
print(final_result)

"""