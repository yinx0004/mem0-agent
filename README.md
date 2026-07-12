# LangGraph + Mem0 长期记忆 Agent

一个工具调用式(ReAct)的对话 Agent:LLM 自主决定何时读写长期记忆,LangGraph 编排决策循环,Mem0 负责记忆存储。

## 架构

```
            ┌─────────────┐
            ▼             │
START -> agent ──────> tools
            │   (有工具调用时)
            ▼   (无工具调用时)
           END
```

- **agent 节点**: Claude 绑定了两个记忆工具,每一步自主决策——是检索记忆、写入记忆,还是直接回答:
  - `search_memory(query)`: 回答需要用户个人信息(偏好、背景、之前提过的事)时才检索;闲聊、通用知识问题不检索。
  - `save_memory(content)`: 用户透露值得长期记住的新事实时才写入。
- **tools 节点**: 执行 agent 产出的工具调用,结果以 ToolMessage 回流给 agent,agent 可以继续调工具或输出最终回答(ReAct 循环)。
- **条件边 `should_continue`**: LLM 的决策落点——产出了工具调用就路由到 tools,否则本轮结束。

写入侧仍由 Mem0 内部的 LLM 做二次加工:对新事实与已有记忆做抽取、去重、合并/更新判断(比如"喜欢拿铁"改口"改喝美式"会更新旧记忆而非并存),还会把"下个月"这类相对时间转成绝对时间。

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
cd mem0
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
- **检索数量/相关性**:调整 `_run_search_memory` 里 `memory.search(..., top_k=5)` 的 `top_k`,或加 `threshold` 过滤低相关度结果。
- **加更多工具**:在 `@tool` 处再定义新工具(如网页搜索、查数据库),`bind_tools` 和 `execute_tools` 里各加一行,LLM 会在同一个 ReAct 循环里自主编排。
