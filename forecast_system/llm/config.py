"""
大模型接入层 —— 配置管理

密钥一律从环境变量读取，不进入版本库：
    DEEPSEEK_API_KEY      DeepSeek 密钥
    LLM_BASE_URL          自定义 OpenAI 兼容端点（可选）
    LLM_MODEL             模型名（可选）
    LLM_PROVIDER          deepseek / openai / ollama（可选）

也支持本地 Ollama（无需密钥）：
    LLM_PROVIDER=ollama
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace

# 常见服务商的默认端点与模型
PROVIDER_PRESETS = {
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "api_key_env": "DEEPSEEK_API_KEY",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "api_key_env": "OPENAI_API_KEY",
    },
    "ollama": {
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "qwen2.5:7b",
        "api_key_env": "",  # 本地服务不需要密钥
    },
    "custom": {
        "base_url": "http://127.0.0.1:8000/v1",
        "model": "local-model",
        "api_key_env": "LLM_API_KEY",
    },
}


@dataclass(frozen=True)
class LLMConfig:
    """一次调用所需的全部配置。frozen 避免运行期被意外改写。"""

    provider: str = "deepseek"
    base_url: str = "https://api.deepseek.com/v1"
    model: str = "deepseek-chat"
    api_key: str = ""
    temperature: float = 0.3
    max_tokens: int = 1200
    timeout: int = 60
    max_retries: int = 2

    # ---------------- 构造 ----------------
    @classmethod
    def from_env(cls, **overrides) -> "LLMConfig":
        """从环境变量组装配置，overrides 优先级最高。"""
        provider = (os.environ.get("LLM_PROVIDER") or "deepseek").strip().lower()
        preset = PROVIDER_PRESETS.get(provider, PROVIDER_PRESETS["deepseek"])

        key_env = preset["api_key_env"]
        api_key = os.environ.get(key_env, "") if key_env else ""

        cfg = cls(
            provider=provider,
            base_url=os.environ.get("LLM_BASE_URL") or preset["base_url"],
            model=os.environ.get("LLM_MODEL") or preset["model"],
            api_key=api_key.strip(),
        )

        # 可选：用环境变量覆盖温度（评测时设 LLM_TEMPERATURE=0 可消除采样噪声，
        # 生产对话保持 0.3 更自然）
        _temp = os.environ.get("LLM_TEMPERATURE")
        if _temp:
            try:
                cfg = replace(cfg, temperature=float(_temp))
            except ValueError:
                pass

        return replace(cfg, **overrides) if overrides else cfg

    # ---------------- 查询 ----------------
    def is_configured(self) -> bool:
        """本地 Ollama 不需要密钥；云端服务必须有 key。"""
        if self.provider == "ollama":
            return True
        return bool(self.api_key)

    def explain_missing_key(self) -> str:
        preset = PROVIDER_PRESETS.get(self.provider, {})
        env = preset.get("api_key_env") or "LLM_API_KEY"
        return (
            f"未检测到 {self.provider} 的 API Key。\n"
            f"请设置环境变量 {env} 后重启，例如：\n"
            f'    Windows PowerShell:  $env:{env} = "你的密钥"\n'
            f'    Linux / macOS:       export {env}="你的密钥"'
        )

    def chat_url(self) -> str:
        return self.base_url.rstrip("/") + "/chat/completions"

    def describe(self) -> str:
        """用于日志/界面显示的脱敏描述。"""
        key_state = "已配置" if self.api_key else ("不需要" if self.provider == "ollama" else "缺失")
        return f"{self.provider} / {self.model} @ {self.base_url}（密钥: {key_state}）"
