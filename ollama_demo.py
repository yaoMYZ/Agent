from __future__ import annotations

import json
from typing import Any

from ollama import chat


class OllamaDemo:
    PROMPT_TEMPLATE = "你是一个{role}，用{style}方式，介绍{topic}。"

    def __init__(self, *, model: str):
        self.model = model

    def build_prompt(self, *, role: str, style: str, topic: str) -> str:
        return self.PROMPT_TEMPLATE.format(role=role, style=style, topic=topic)

    def stream_chat(
        self,
        *,
        messages: list[dict[str, Any]],
        think: bool = False,
        options: dict[str, Any] | None = None,
        show_thinking: bool = False,
    ) -> str:
        stream = chat(
            model=self.model,
            messages=messages,
            stream=True,
            think=think,
            options=options,
        )

        content = ""
        for chunk in stream:
            thinking = getattr(chunk.message, "thinking", None)
            if show_thinking and thinking:
                print(thinking, end="", flush=True)
                continue

            if chunk.message.content:
                content += chunk.message.content
                print(chunk.message.content, end="", flush=True)

        print("\n\n---\n\n")
        return content

    def chatollama_invoke_formatted(
        self,
        *,
        prompt: str,
    ) -> dict[str, Any]:
        from pydantic import BaseModel, Field

        from langchain_core.output_parsers import PydanticOutputParser
        from langchain_core.prompts import PromptTemplate
        from langchain_ollama import ChatOllama

        class ExplainResult(BaseModel):
            topic: str = Field(min_length=1)
            answer: str = Field(min_length=1)
            analogy: str = Field(min_length=1)

        llm = ChatOllama(
            model=self.model,
            temperature=0.2,
            think=False,
        )

        parser = PydanticOutputParser(pydantic_object=ExplainResult)
        prompt_template = PromptTemplate(
            template=(
                "你是一个严谨的中文助教。\n"
                "请严格按格式要求输出，且不要输出任何多余文字。\n\n"
                "{format_instructions}\n\n"
                "用户需求：\n"
                "{user_prompt}\n"
            ),
            input_variables=["user_prompt"],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )

        chain = prompt_template | llm | parser

        try:
            result = chain.invoke({"user_prompt": prompt})
        except Exception:
            return {"topic": "", "answer": "", "analogy": ""}
        return result
        
        # if hasattr(result, "model_dump"):
        #     return result.model_dump()
        # return result.dict()

    def print_json(self, data: dict[str, Any]) -> None:
        print(json.dumps(data, ensure_ascii=False, indent=2))


def main() -> None:
    demo = OllamaDemo(model="qwen3.5:9b")
    prompt = demo.build_prompt(
        role="数学老师",
        style="通俗易懂",
        topic="勾股定理",
    )

    # demo.stream_chat(
    #     messages=[
    #         {
    #             "role": "user",
    #             "content": prompt,
    #         }
    #     ],
    #     think=False,
    # )

    try:
        result = demo.chatollama_invoke_formatted(
            prompt=prompt,
        )
        print(result)
        # demo.print_json(result)
    except ModuleNotFoundError as e:
        print(f"缺少依赖：{e}. 请安装 langchain-ollama 后再运行 ChatOllama 示例。")


if __name__ == "__main__":
    main()
