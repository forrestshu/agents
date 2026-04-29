"""教学用精简 Agent：终端提问 + stream updates 显示工具调用过程。"""

import os
import sys

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_deepseek import ChatDeepSeek


@tool
def multiply(a: float, b: float) -> float:
    """两数相乘。"""
    return a * b


@tool
def add(a: float, b: float) -> float:
    """两数相加。"""
    return a + b


def build_agent():
    load_dotenv()
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise SystemExit("缺少 DEEPSEEK_API_KEY：在 .env 写 DEEPSEEK_API_KEY=你的密钥")
    model = ChatDeepSeek(model="deepseek-chat", temperature=0)
    return create_agent(
        model,
        tools=[multiply, add],
        system_prompt="算术必须用 multiply 和 add，不要心算。",
    )


def main() -> None:
    agent = build_agent()
    question = " ".join(sys.argv[1:]).strip() or input("请输入问题: ").strip()
    if not question:
        raise SystemExit("未输入问题，已退出。")
    for step in agent.stream(
        {"messages": [{"role": "user", "content": question}]},
        stream_mode="updates",
    ):
        print(step)


if __name__ == "__main__":
    main()
