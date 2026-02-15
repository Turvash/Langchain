from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.runnables import RunnableParallel, RunnableBranch,RunnableLambda
from pydantic import BaseModel, Field
from typing import Literal
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id = "deepseek-ai/DeepSeek-V3.2",
    task= "text-generation"
)

model = ChatHuggingFace(llm = llm)

parser1 = StrOutputParser()

class Feedback(BaseModel):
    sentiment: Literal["Positive", "Negative", "Neutral"] = Field(description="The sentiment of the review")

parser2 = PydanticOutputParser(pydantic_object=Feedback)

prompt1 = PromptTemplate(
    template="Classify the sentiment of the following review as Positive, Negative, or Neutral:\n\nReview: {review}\n {format_instructions}",
    input_variables=["review"],
    partial_variables={"format_instructions": parser2.get_format_instructions()}
)

classifier_chain = prompt1 | model | parser2


prompt2 = PromptTemplate(
    template = "Write an appropriate response to this positive review \n {Review}",
    input_variables = ["Review"]
)

prompt3 = PromptTemplate(
    template = "Write an appropriate response to this negative review \n {Review}",
    input_variables = ["Review"]
)

branch_chain = RunnableBranch(
    (lambda x:x.sentiment == "Positive", prompt2 | model | parser1),
    (lambda x:x.sentiment == "Negative", prompt3 | model | parser1),
    RunnableLambda(lambda x : "No sentiment found")
    )

chain = classifier_chain | branch_chain

result = chain.invoke({"review":"I absolutely love this product."})
print(result)
chain.get_graph().print_ascii()