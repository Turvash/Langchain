from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from typing import Literal, TypedDict, Annotated, Optional
from pydantic import BaseModel,Field

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id = "deepseek-ai/DeepSeek-V3.2",
    task= "text-generation"
)

model = ChatHuggingFace(llm = llm)

class Review(BaseModel):
    key_thems: list[str] = Field(description= "what are the key themes discussed in the review")
    summary:str =  Field(description = "Provide a brief summary of the review")
    sentiment: Literal["positive", "negative", "neutral"] = Field(description = "The sentiment of the review")
    pros : Optional[str] = Field(description = "The positive aspects mentioned in the review")
    cons : Optional[str] = Field(description = "The negative aspects mentioned in the review")
"""
class Review(TypedDict):
    summary:Annotated[str, "A brief summary of the review"]
    sentiment:Annotated[str, "The sentiment of the review"]
    pros : Annotated[Optional[str], "The positive aspects mentioned in the review"]
    cons : Annotated[Optional[str], "The negative aspects mentioned in the review"]
"""

structured_model = model.with_structured_output(Review)

result = structured_model.invoke("The Acer Aspire 5 is a phenomenal value for everyday productivity and multitasking. Its performance for the price is impressive, handling web browsing, document creation, and streaming with ease. The laptop runs cool and quiet during casual use, which is a major plus. While the speakers are not groundbreaking, the port selection (including USB-C and HDMI) is excellent for this price range. This machine is a reliable workhorse, ideal for students or professionals needing a dependable and budget-friendly computer.")

print(result)