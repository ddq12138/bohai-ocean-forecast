"""
渤海海洋预报系统 —— 大模型接入层

模块划分：

    config.py   配置与密钥管理（环境变量，不落盘）
    client.py   OpenAI 兼容客户端（urllib 实现，支持流式 / JSON / function calling）
    prompts.py  提示词模板
    tools.py    预报结果查询工具（供模型 function calling）
    rag.py      TF-IDF 检索增强，知识库来自项目已有记录文件
    agent.py    工具调用循环
    chat_widget.py  PyQt 聊天面板（可选，依赖 PyQt5）

典型用法：

    from llm import LLMConfig, LLMClient, ForecastContext, ForecastAgent

    client = LLMClient(LLMConfig.from_env())
    ctx = ForecastContext(prediction_results, regions=valid_regions)
    agent = ForecastAgent(client, ctx)
    print(agent.ask("未来一周渤海海温整体是升还是降？").answer)
"""

from .agent import AgentResult, AgentStep, ForecastAgent
from .client import ChatResult, LLMClient, LLMError, ToolCall
from .config import LLMConfig
from .prompts import build_messages, describe_context
from .rag import Document, TfidfIndex, build_default_index, build_knowledge_base
from .tools import ForecastContext, ToolRegistry

__all__ = [
    "LLMConfig",
    "LLMClient",
    "LLMError",
    "ChatResult",
    "ToolCall",
    "ForecastContext",
    "ToolRegistry",
    "ForecastAgent",
    "AgentResult",
    "AgentStep",
    "Document",
    "TfidfIndex",
    "build_default_index",
    "build_knowledge_base",
    "build_messages",
    "describe_context",
]
