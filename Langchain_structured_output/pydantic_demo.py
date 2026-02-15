from pydantic import BaseModel
from typing import Optional


class Student(BaseModel):

    name : str
    age: Optional[int] = None

new_student = {"name": "Alice", "age": 20}
student = Student(**new_student)
print(student)