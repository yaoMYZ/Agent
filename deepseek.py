import os

api_key = os.environ.get("DEEPSEEK_API_KEY")
if not api_key:
    raise RuntimeError("Missing DEEPSEEK_API_KEY in environment")

base_url = os.environ.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com"
model = os.environ.get("DEEPSEEK_MODEL") or "deepseek-v4-flash"

from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model=model,
    api_key=api_key,
    base_url=base_url,
    temperature=0,
)
    

from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser

from langchain_core.prompts import PromptTemplate
from typing import List


class PersonalInfo(BaseModel):
    names: List[str] = Field(default_factory=list)
    birthdays: List[str] = Field(default_factory=list)
    occupations: List[str] = Field(default_factory=list)
    addresses: List[str] = Field(default_factory=list)
    phone_numbers: List[str] = Field(default_factory=list)
    emails: List[str] = Field(default_factory=list)
    id_numbers: List[str] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


parser = PydanticOutputParser(pydantic_object=PersonalInfo)

prompt = PromptTemplate(
    template=(
        "你是信息抽取系统。给定一段文本，抽取其中出现的个人信息，并按要求输出。\n"
        "抽取项：人名、生日、职业、地址、电话、邮箱、证件号。\n"
        "要求：\n"
        "1) 严格按照格式说明输出，且只能输出一个 JSON 对象。\n"
        "2) 没有的信息用空数组。\n"
        "3) 保持原文信息，不要编造。\n\n"
        "{format_instructions}\n\n"
        "文本：\n"
        "{text}\n"
    ),
    input_variables=["text"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

chain = prompt | llm | parser


def extract_personal_info(text: str) -> dict:
    result = chain.invoke({"text": text})
    if hasattr(result, "model_dump"):
        return result.model_dump()
    return result.dict()

if __name__ == "__main__":
    sample = "我叫张三，1992年5月20日出生，在上海做产品经理。地址：上海市浦东新区世纪大道100号，电话：138-0013-8000，邮箱 zhangsan@example.com。"
    result = extract_personal_info(sample)
    print(result)
