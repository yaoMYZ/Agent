from __future__ import annotations

from langchain_classic.chains import ConversationChain
from langchain_classic.memory import (
    ConversationBufferMemory,
    ConversationBufferWindowMemory,
    ConversationSummaryMemory,
)
from langchain_ollama import ChatOllama


class MemoryDemo:
    """使用 LangChain 记忆系统 + Qwen3.5 的对话示例。"""

    def __init__(self, *, model: str = "qwen3.5:9b"):
        self.llm = ChatOllama(
            model=model,
            temperature=0.7,
        )

    # ────────────────────────────── 1. BufferMemory ──────────────────────────────

    def demo_buffer_memory(self) -> None:
        """ConversationBufferMemory：完整保留所有对话历史。"""
        print("=" * 60)
        print("1. ConversationBufferMemory — 完整记忆")
        print("=" * 60)

        memory = ConversationBufferMemory()
        chain = ConversationChain(llm=self.llm, memory=memory, verbose=False)

        print(chain.predict(input="你好！我是小明。"))
        print(chain.predict(input="我刚才自我介绍时说了什么名字？"))
        print(chain.predict(input="你还记得我们第一次见面时我叫什么吗？"))

    # ────────────────────── 2. BufferWindowMemory ──────────────────────

    def demo_window_memory(self) -> None:
        """ConversationBufferWindowMemory：只记住最近 k 轮对话。"""
        print("\n" + "=" * 60)
        print("2. ConversationBufferWindowMemory(k=2) — 滑窗记忆")
        print("=" * 60)

        memory = ConversationBufferWindowMemory(k=2)
        chain = ConversationChain(llm=self.llm, memory=memory, verbose=False)

        print(chain.predict(input="我想养一只猫。"))
        print(chain.predict(input="我最喜欢的颜色是蓝色。"))
        print(chain.predict(input="我住在上海。"))
        print(chain.predict(input="你还记得我想养什么宠物吗？"))  # 应该记得（在窗口内）
        print(chain.predict(input="我最喜欢的颜色是什么？"))  # 可能被遗忘（超出窗口）

    # ────────────────────── 3. SummaryMemory ──────────────────────

    def demo_summary_memory(self) -> None:
        """ConversationSummaryMemory：LLM 自动总结对话历史。"""
        print("\n" + "=" * 60)
        print("3. ConversationSummaryMemory — 总结式记忆")
        print("=" * 60)

        memory = ConversationSummaryMemory(llm=self.llm)
        chain = ConversationChain(llm=self.llm, memory=memory, verbose=False)

        print(chain.predict(input="你好，我是小明，今年25岁。"))
        print(chain.predict(input="我在北京工作，是一名软件工程师。"))
        print(chain.predict(input="我的爱好是摄影和徒步旅行。"))
        print(chain.predict(input="综合以上信息，请简要介绍一下我。"))

    # ────────────────────── 4. 对比演示 ──────────────────────

    def demo_comparison(self) -> None:
        """三种记忆策略在长对话中的行为对比。"""
        print("\n" + "=" * 60)
        print("4. 三种记忆策略对比")
        print("=" * 60)

        memories: dict[str, ConversationBufferMemory] = {
            "Buffer(全量)": ConversationBufferMemory(),
            "Window(k=2)": ConversationBufferWindowMemory(k=2),
            "Summary": ConversationSummaryMemory(llm=self.llm),
        }

        chains = {
            name: ConversationChain(llm=self.llm, memory=mem, verbose=False)
            for name, mem in memories.items()
        }

        questions = [
            "我的名字是小红。",
            "我喜欢编程。",
            "我养了一只金毛叫豆豆。",
            "我住在深圳。",
        ]

        # 逐个提问，打印每条链的回复
        for i, q in enumerate(questions, 1):
            print(f"\n  ── 第{i}轮: {q}")
            for name, chain in chains.items():
                answer = chain.predict(input=q)
                print(f"    [{name}]: {answer}")

        # 测试记忆是否还记得早期信息
        print("\n  ── 记忆测试: 我最早介绍自己叫什么名字？")
        for name, chain in chains.items():
            answer = chain.predict(input="我的名字是什么？")
            print(f"    [{name}]: {answer}")


def main() -> None:
    demo = MemoryDemo()

    demo.demo_buffer_memory()
    demo.demo_window_memory()
    demo.demo_summary_memory()
    demo.demo_comparison()


if __name__ == "__main__":
    main()
