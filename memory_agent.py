"""
基于 LangGraph + Mem0 的长期记忆 Agent。

架构:
- LangGraph 负责单轮对话内的执行流程(检索记忆 -> 调用模型 -> 写入记忆),
  并用 MemorySaver checkpointer 维护同一 thread 内的短期对话历史。
- Mem0(本地 OSS 模式,向量库为本地持久化的 Chroma)负责跨会话的长期记忆:
  自动从对话中抽取、去重、更新关于用户的事实,并在下次对话时按语义检索召回。
- LLM 统一使用 Anthropic Claude,同时用作对话模型和 Mem0 内部做事实抽取/合并判断的模型。
"""

import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from mem0 import Memory

load_dotenv()

ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5")
# mem0 内部做事实抽取的模型。mem0 调用 Anthropic 时固定携带 temperature 参数,
# 而 claude-sonnet-5 等新模型已不接受该参数,故这里用仍支持它的 Haiku(更快更便宜,适合抽取任务)。
MEM0_LLM_MODEL = os.getenv("MEM0_LLM_MODEL", "claude-haiku-4-5-20251001")
MEM0_DATA_PATH = os.path.join(os.path.dirname(__file__), "mem0_data", "chroma")

SYSTEM_TEMPLATE = """你是一个具有长期记忆能力的助手。以下是你从过往对话中记住的、关于当前用户的信息,\
请在回答时自然地参考这些信息,不要生硬地复述它们:

{memories}

如果记忆与当前问题无关,就忽略它们,正常回答即可。"""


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
llm = ChatAnthropic(model=ANTHROPIC_MODEL)


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    user_id: str
    memories: str


def retrieve_memories(state: AgentState) -> dict:
    query = state["messages"][-1].content
    results = memory.search(query=query, filters={"user_id": state["user_id"]}, top_k=5)
    hits = results.get("results", []) if isinstance(results, dict) else results
    if hits:
        memories_text = "\n".join(f"- {hit['memory']}" for hit in hits)
    else:
        memories_text = "(暂无相关记忆)"
    return {"memories": memories_text}


def call_model(state: AgentState) -> dict:
    system_prompt = SYSTEM_TEMPLATE.format(memories=state["memories"])
    response = llm.invoke([SystemMessage(content=system_prompt), *state["messages"]])
    return {"messages": [response]}


def save_memory(state: AgentState) -> dict:
    user_message = state["messages"][-2].content
    assistant_message = state["messages"][-1].content
    memory.add(
        messages=[
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": assistant_message},
        ],
        user_id=state["user_id"],
    )
    return {}


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("retrieve_memories", retrieve_memories)
    graph.add_node("call_model", call_model)
    graph.add_node("save_memory", save_memory)

    graph.add_edge(START, "retrieve_memories")
    graph.add_edge("retrieve_memories", "call_model")
    graph.add_edge("call_model", "save_memory")
    graph.add_edge("save_memory", END)

    return graph.compile(checkpointer=MemorySaver())


app = build_graph()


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

        result = app.invoke(
            {"messages": [HumanMessage(content=user_input)], "user_id": user_id},
            config={"configurable": {"thread_id": user_id}},
        )
        print(f"Agent: {result['messages'][-1].content}\n")


if __name__ == "__main__":
    main()
