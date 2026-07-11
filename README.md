# LangGraph + Mem0 长期记忆 Agent

一个用 LangGraph 编排执行流程、用 Mem0 做长期记忆存储的对话 Agent。

## 架构

```
START -> retrieve_memories -> call_model -> save_memory -> END
```

- **retrieve_memories**: 用当前用户消息作为 query,从 Mem0 中按 `user_id` 语义检索相关的历史记忆,拼进后续的 system prompt。
- **call_model**: 用 Claude(langchain-anthropic)结合"检索到的记忆 + 当前对话历史"生成回复。
- **save_memory**: 把这一轮的 user/assistant 消息交给 Mem0,由 Mem0 内部的 LLM 自动抽取值得记住的事实、去重/更新后写入向量库。

两层记忆分工:
- **LangGraph 的 `MemorySaver` checkpointer**:同一个 `thread_id`(这里用 `user_id`)内的短期对话历史,进程重启会丢失。
- **Mem0**:跨会话、跨进程持久化的长期记忆,存放在本地 `./mem0_data/chroma` 目录,重启后依然存在。

## 依赖组件

- LLM(对话 + Mem0 内部事实抽取):Anthropic Claude
- 向量库:本地持久化 Chroma(无需额外起服务/容器)
- Embedding:本地 HuggingFace `sentence-transformers/all-MiniLM-L6-v2`(首次运行会自动下载模型,之后离线可用)

全程只需要一个 `ANTHROPIC_API_KEY`,不依赖 OpenAI 或 Mem0 云服务。

## 使用方法

```bash
cd /Users/bytedance/mem0
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# 编辑 .env,填入你的 ANTHROPIC_API_KEY

python memory_agent.py
```

运行后会先让你输入一个用户名(作为 `user_id`),不同用户名的记忆互相隔离。之后正常聊天即可,输入 `exit` 或 `quit` 退出。下次用相同用户名启动,Agent 会记得之前聊过的相关内容。

## 可调整的点

- **换成 OpenAI 对话模型**:把 `memory_agent.py` 里的 `ChatAnthropic` 换成 `ChatOpenAI`,并把 `llm` 段配置的 `provider` 从 `anthropic` 换成 `openai`。
- **换向量库**:Mem0 支持 Qdrant、pgvector、Milvus 等近 20 种向量库,把 `vector_store.provider` 换掉并补上对应 config 即可,详见 [Mem0 文档](https://docs.mem0.ai)。
- **检索数量/相关性**:调整 `retrieve_memories` 里 `memory.search(..., top_k=5)` 的 `top_k`,或加 `threshold` 过滤低相关度结果。
