"""
基于 LangGraph + Mem0 的长期记忆 Agent(工具调用式 ReAct 架构)。

架构:
- LLM 是决策中心:每轮对话中由它自主决定是否调用记忆工具、调用哪个、何时结束。
  - search_memory: 需要用户个人信息时,LLM 主动检索长期记忆(闲聊则不检索)。
  - save_memory:   用户透露值得长期记住的事实时,LLM 主动写入长期记忆。
- LangGraph 提供 ReAct 循环:agent 节点产出工具调用 -> tools 节点执行 -> 结果回流 agent,
  直到 LLM 决定不再调用工具、直接输出回答;并用 MemorySaver 维护同一 thread 的短期对话历史。
- Mem0(本地 OSS 模式,向量库为本地持久化 Chroma)负责跨会话长期记忆的抽取、去重与更新。
- 对话模型为 Anthropic Claude;Mem0 内部的事实抽取用 Haiku(claude-sonnet-5 等新模型
  已不接受 mem0 固定传入的 temperature 参数,且抽取任务用 Haiku 更快更便宜)。
"""

import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from mem0 import Memory

load_dotenv()

ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5")
MEM0_LLM_MODEL = os.getenv("MEM0_LLM_MODEL", "claude-haiku-4-5-20251001")
MEM0_DATA_PATH = os.path.join(os.path.dirname(__file__), "mem0_data", "chroma")

SYSTEM_PROMPT = """你是一个具有长期记忆能力的助手,可以使用两个记忆工具:

- search_memory: 检索你过去记住的关于当前用户的事实。当回答需要用户的个人信息 \
(偏好、背景、之前提过的事情)时才调用;与用户个人无关的问题不要调用。
- save_memory: 当用户透露了值得长期记住的新事实(姓名、偏好、习惯、工作背景、重要计划等), \
调用它存下来。一次对话中同一个事实只需存一次;寒暄和与用户个人无关的内容不要存。

工具用完后,用自然、简洁的中文回答用户。参考记忆时自然地融入回答,不要生硬复述。"""


def build_memory_client() -> Memory:
    config = {
        "vector_store": {
            "provider": "chroma",
            "config": {
                "collection_name": "agent_memory",
                "path": MEM0_DATA_PATH,
            },
        },
        "llm": {
            "provider": "anthropic",
            "config": {
                "model": MEM0_LLM_MODEL,
                "temperature": 0.1,
                "max_tokens": 2000,
            },
        },
        "embedder": {
            "provider": "huggingface",
            "config": {
                "model": "sentence-transformers/all-MiniLM-L6-v2",
            },
        },
    }
    return Memory.from_config(config)


memory = build_memory_client()


# 这两个 @tool 只提供名称/参数/说明(schema),供 LLM 决策时理解工具用途;
# 实际执行在 execute_tools 节点里完成,因为执行时还需要 state 中的 user_id。
@tool
def search_memory(query: str) -> str:
    """检索关于当前用户的长期记忆。query 用一句话描述想找的信息,例如"用户的饮品偏好"。"""
    raise NotImplementedError  # pragma: no cover - schema only


@tool
def save_memory(content: str) -> str:
    """把关于当前用户的一条新事实写入长期记忆。content 是完整独立的一句话,例如"用户喜欢喝拿铁"。"""
    raise NotImplementedError  # pragma: no cover - schema only


llm = ChatAnthropic(model=ANTHROPIC_MODEL).bind_tools([search_memory, save_memory])


def _run_search_memory(query: str, user_id: str) -> str:
    results = memory.search(query=query, filters={"user_id": user_id}, top_k=5)
    hits = results.get("results", []) if isinstance(results, dict) else results
    if not hits:
        return "(没有找到相关记忆)"
    return "\n".join(f"- {hit['memory']}" for hit in hits)


def _run_save_memory(content: str, user_id: str) -> str:
    # infer=True 让 mem0 对新事实与已有记忆做合并/更新/去重判断
    memory.add(messages=[{"role": "user", "content": content}], user_id=user_id)
    return "已存入长期记忆"


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    user_id: str


def call_agent(state: AgentState) -> dict:
    response = llm.invoke([SystemMessage(content=SYSTEM_PROMPT), *state["messages"]])
    return {"messages": [response]}


def execute_tools(state: AgentState) -> dict:
    tool_messages = []
    for tool_call in state["messages"][-1].tool_calls:
        name, args = tool_call["name"], tool_call["args"]
        if name == "search_memory":
            result = _run_search_memory(args["query"], state["user_id"])
        elif name == "save_memory":
            result = _run_save_memory(args["content"], state["user_id"])
        else:
            result = f"未知工具: {name}"
        tool_messages.append(ToolMessage(content=result, tool_call_id=tool_call["id"]))
    return {"messages": tool_messages}


def should_continue(state: AgentState) -> str:
    # LLM 的自主决策点:产出了工具调用就去执行,否则本轮结束
    if state["messages"][-1].tool_calls:
        return "tools"
    return END


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("agent", call_agent)
    graph.add_node("tools", execute_tools)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    return graph.compile(checkpointer=MemorySaver())


app = build_graph()


def _message_text(message) -> str:
    content = message.content
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if isinstance(block, dict))
    return content


def main():
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise SystemExit("请先在 .env 中设置 ANTHROPIC_API_KEY(可参考 .env.example)")

    user_id = input("请输入你的用户名(用于区分不同用户的长期记忆): ").strip() or "default_user"
    print(f"\n你好,{user_id}! 开始对话吧(输入 exit 或 quit 退出)。\n")

    while True:
        user_input = input("你: ").strip()
        if user_input.lower() in ("exit", "quit"):
            break
        if not user_input:
            continue

        for event in app.stream(
            {"messages": [HumanMessage(content=user_input)], "user_id": user_id},
            config={"configurable": {"thread_id": user_id}},
            stream_mode="updates",
        ):
            for node, update in event.items():
                if node == "agent":
                    message = update["messages"][-1]
                    if message.tool_calls:
                        for tool_call in message.tool_calls:
                            print(f"  🔧 {tool_call['name']}({tool_call['args']})")
                    else:
                        print(f"Agent: {_message_text(message)}\n")


if __name__ == "__main__":
    main()
