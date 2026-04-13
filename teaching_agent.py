"""最小 ReAct Agent：create_react_agent + 工具。需 OPENAI_API_KEY（可在项目根 .env）。"""

import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent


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
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("缺少 OPENAI_API_KEY：export 或在项目根 .env 里配置")
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    return create_react_agent(
        model,
        [multiply, add],
        prompt="算术必须用 multiply 和 add，不要心算。",
    )


def main() -> None:
    agent = build_agent()
    question = "算一下 (12.5 * 4) + 3，用工具分步完成。"
    print(question, "\n")
    for step in agent.stream(
        {"messages": [HumanMessage(content=question)]},
        stream_mode="updates",
    ):
        print(step)


if __name__ == "__main__":
    main()
