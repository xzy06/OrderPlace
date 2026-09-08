"""
============================================================================
LLM 适配器 - 支持多种LLM API (LLM Adapters)
============================================================================

为进化搜索提供LLM生成函数接口

支持:
- OpenAI (GPT-4, GPT-3.5)
- Anthropic (Claude)
- 本地模型 (Ollama, vLLM)
- Mock (测试用)

作者: Mo
日期: 2026.01
============================================================================
"""

import os
import json
import time
from typing import Callable, Optional
from abc import ABC, abstractmethod


class LLMAdapter(ABC):
    """LLM适配器基类"""
    
    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """生成响应"""
        pass
    
    def generate_with_stats(self, system_prompt: str, user_prompt: str) -> dict:
        """生成响应并返回统计信息（token消耗和推理时间）
        
        Returns:
            dict: {
                'content': str,
                'usage': {'prompt_tokens': int, 'completion_tokens': int, 'total_tokens': int},
                'inference_time': float  # 秒
            }
        """
        start_time = time.time()
        content = self.generate(system_prompt, user_prompt)
        inference_time = time.time() - start_time
        return {
            'content': content,
            'usage': {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0},
            'inference_time': inference_time
        }


class OpenAIAdapter(LLMAdapter):
    """OpenAI API适配器"""
    
    def __init__(
        self,
        model: str = "gpt-4",
        api_key: str = None,
        temperature: float = 0.7,
        max_tokens: int = 2000
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        if not self.api_key:
            raise ValueError("OpenAI API key not provided. Set OPENAI_API_KEY environment variable.")
        
        try:
            import openai
            self.client = openai.OpenAI(api_key=self.api_key)
        except ImportError:
            raise ImportError("Please install openai: pip install openai")
    
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        return response.choices[0].message.content
    
    def generate_with_stats(self, system_prompt: str, user_prompt: str) -> dict:
        start_time = time.time()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        inference_time = time.time() - start_time
        usage = response.usage
        return {
            'content': response.choices[0].message.content,
            'usage': {
                'prompt_tokens': usage.prompt_tokens if usage else 0,
                'completion_tokens': usage.completion_tokens if usage else 0,
                'total_tokens': usage.total_tokens if usage else 0
            },
            'inference_time': inference_time
        }

class ChatAnywhereAdapter(LLMAdapter):
    """OpenAI API适配器"""
    
    def __init__(
        self,
        model: str = "gpt-4",
        api_key: str = None,
        temperature: float = 0.7,
        max_tokens: int = 2000
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("ChatAnywhere_API_KEY")
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        if not self.api_key:
            raise ValueError("ChatAnywhere API key not provided. Set ChatAnywhere_API_KEY environment variable.")
        
        try:
            import openai
            self.client = openai.OpenAI(api_key=self.api_key, base_url="https://api.chatanywhere.tech/v1")
        except ImportError:
            raise ImportError("Please install openai: pip install openai")
    
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        return response.choices[0].message.content
    
    def generate_with_stats(self, system_prompt: str, user_prompt: str) -> dict:
        start_time = time.time()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        inference_time = time.time() - start_time
        usage = response.usage
        return {
            'content': response.choices[0].message.content,
            'usage': {
                'prompt_tokens': usage.prompt_tokens if usage else 0,
                'completion_tokens': usage.completion_tokens if usage else 0,
                'total_tokens': usage.total_tokens if usage else 0
            },
            'inference_time': inference_time
        }

class AnthropicAdapter(LLMAdapter):
    """Anthropic Claude API适配器"""
    
    def __init__(
        self,
        model: str = "claude-3-sonnet-20240229",
        api_key: str = None,
        temperature: float = 0.7,
        max_tokens: int = 2000
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        if not self.api_key:
            raise ValueError("Anthropic API key not provided. Set ANTHROPIC_API_KEY environment variable.")
        
        try:
            import anthropic
            self.client = anthropic.Anthropic(api_key=self.api_key)
        except ImportError:
            raise ImportError("Please install anthropic: pip install anthropic")
    
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.messages.create(
            model=self.model,
            system=system_prompt,
            messages=[
                {"role": "user", "content": user_prompt}
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        return response.content[0].text
    
    def generate_with_stats(self, system_prompt: str, user_prompt: str) -> dict:
        start_time = time.time()
        response = self.client.messages.create(
            model=self.model,
            system=system_prompt,
            messages=[
                {"role": "user", "content": user_prompt}
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        inference_time = time.time() - start_time
        usage = response.usage
        return {
            'content': response.content[0].text,
            'usage': {
                'prompt_tokens': usage.input_tokens if usage else 0,
                'completion_tokens': usage.output_tokens if usage else 0,
                'total_tokens': (usage.input_tokens + usage.output_tokens) if usage else 0
            },
            'inference_time': inference_time
        }


class OllamaAdapter(LLMAdapter):
    """Ollama本地模型适配器"""
    
    def __init__(
        self,
        model: str = "llama3",
        host: str = "http://localhost:11434",
        temperature: float = 0.7
    ):
        self.model = model
        self.host = host
        self.temperature = temperature
        
        try:
            import requests
            self.requests = requests
        except ImportError:
            raise ImportError("Please install requests: pip install requests")
    
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = self.requests.post(
            f"{self.host}/api/generate",
            json={
                "model": self.model,
                "prompt": f"{system_prompt}\n\nUser: {user_prompt}",
                "stream": False,
                "options": {
                    "temperature": self.temperature
                }
            }
        )
        response.raise_for_status()
        return response.json()["response"]


class MockAdapter(LLMAdapter):
    """模拟适配器（用于测试）"""
    
    def __init__(self, strategies: list = None):
        self.strategies = strategies or self._default_strategies()
        self.call_count = 0
    
    def _default_strategies(self):
        strategies = [
            """```python
def compute_priority(node_id, ctx):
    area = ctx.get_node_attr(node_id, 'area', 0)
    degree = ctx.get_node_attr(node_id, 'degree', 0)
    
    if not ctx.placed_macros:
        return -(area * degree)
    
    connectivity = 0
    for pid in ctx.placed_macros:
        connectivity += len(ctx.get_shared_nets(node_id, pid))
    
    progress = len(ctx.placed_macros) / (len(ctx.placed_macros) + len(ctx.remaining_macros))
    
    return -(degree * (1 - progress) * 50 + connectivity * progress * 30 + area * 0.001)
```""",
            """```python
def compute_priority(node_id, ctx):
    degree = ctx.get_node_attr(node_id, 'degree', 0)
    
    if not ctx.placed_macros:
        return -degree * 100
    
    # Count urgency: how many nets already have placed macros
    urgency = 0
    for net_id in ctx.node_nets.get(node_id, []):
        if net_id in ctx.hpwl_info:
            urgency += 1
    
    connectivity = sum(len(ctx.get_shared_nets(node_id, pid)) for pid in ctx.placed_macros)
    
    return -(urgency * 40 + connectivity * 20 + degree * 5)
```""",
            """```python
def compute_priority(node_id, ctx):
    if not ctx.placed_macros:
        return -(ctx.get_node_attr(node_id, 'degree', 0) * ctx.get_node_attr(node_id, 'area', 0))
    
    # Spring potential: attraction to connected placed macros
    potential = 0
    for pid in ctx.placed_macros:
        shared = len(ctx.get_shared_nets(node_id, pid))
        if shared > 0:
            potential -= shared * 15
    
    # Penalty for aspect ratio (prefer square-ish)
    w = ctx.get_node_attr(node_id, 'x', 1)
    h = ctx.get_node_attr(node_id, 'y', 1)
    aspect_penalty = abs(w - h) / max(w, h, 1) * 10
    
    return potential + aspect_penalty
```""",
            """```python
def compute_priority(node_id, ctx):
    degree = ctx.get_node_attr(node_id, 'degree', 0)
    area = ctx.get_node_attr(node_id, 'area', 0)
    
    if not ctx.placed_macros:
        return -(degree * 80 + area * 0.005)
    
    # Weighted centroid distance
    total_w, cx, cy = 0, 0, 0
    for pid in ctx.placed_macros:
        shared = len(ctx.get_shared_nets(node_id, pid))
        if shared > 0:
            pos = ctx.placed_macros[pid]
            cx += pos.get('center_loc_x', 0) * shared
            cy += pos.get('center_loc_y', 0) * shared
            total_w += shared
    
    cluster_score = total_w * 20 if total_w > 0 else 0
    
    return -(cluster_score + degree * 10)
```"""
        ]
    
        responses = []
        for index, strategy in enumerate(strategies, 1):
            function = strategy.strip().removeprefix("```python").removesuffix("```").strip()
            function = function.replace("def compute_priority(node_id, ctx):",
                                        "def compute_priority(self, node_id, ctx):", 1)
            method = "\n".join("    " + line for line in function.splitlines())
            responses.append(
                f'<CODE_SNIPPET>\nclass MockStrategy{index}(DynamicOrderGenerator):\n'
                f'    name = "mock_strategy_{index}"\n'
                '    description = "Offline example; not an LLM-discovered research result"\n'
                + method + '\n\n'
                '    def select_next(self, ctx):\n'
                '        if not ctx.remaining_macros:\n'
                '            return None\n'
                '        return min(ctx.remaining_macros, key=lambda node: self.compute_priority(node, ctx))\n'
                '</CODE_SNIPPET>'
            )
        return responses

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        strategy = self.strategies[self.call_count % len(self.strategies)]
        self.call_count += 1
        time.sleep(0.1)  # 模拟延迟
        return strategy
    
    def generate_with_stats(self, system_prompt: str, user_prompt: str) -> dict:
        start_time = time.time()
        content = self.generate(system_prompt, user_prompt)
        inference_time = time.time() - start_time
        # Mock: 估算 token 数
        prompt_tokens = len((system_prompt + user_prompt).split()) * 4 // 3
        completion_tokens = len(content.split()) * 4 // 3
        return {
            'content': content,
            'usage': {
                'prompt_tokens': prompt_tokens,
                'completion_tokens': completion_tokens,
                'total_tokens': prompt_tokens + completion_tokens
            },
            'inference_time': inference_time
        }


def create_llm_adapter(
    provider: str = "mock",
    **kwargs
) -> Callable[[str, str], str]:
    """
    创建LLM适配器函数
    
    Args:
        provider: "openai", "anthropic", "ollama", "mock", "chatanywhere"
        **kwargs: 传递给适配器的参数
    
    Returns:
        generate_fn: (system_prompt, user_prompt) -> response
    """
    adapters = {
        "openai": OpenAIAdapter,
        "anthropic": AnthropicAdapter,
        "ollama": OllamaAdapter,
        "mock": MockAdapter,
        "chatanywhere": ChatAnywhereAdapter
    }
    
    if provider not in adapters:
        raise ValueError(f"Unknown provider: {provider}. Choose from: {list(adapters.keys())}")
    
    adapter = adapters[provider](**kwargs)
    return adapter.generate_with_stats


# ============================================================================
# 便捷函数
# ============================================================================

def get_openai_generator(
    model: str = "gpt-4",
    api_key: str = None,
    temperature: float = 0.7
) -> Callable[[str, str], dict]:
    """获取OpenAI生成函数（返回包含 content, usage, inference_time 的 dict）"""
    return create_llm_adapter("openai", model=model, api_key=api_key, temperature=temperature)


def get_claude_generator(
    model: str = "claude-3-sonnet-20240229",
    api_key: str = None,
    temperature: float = 0.7
) -> Callable[[str, str], dict]:
    """获取Claude生成函数（返回包含 content, usage, inference_time 的 dict）"""
    return create_llm_adapter("anthropic", model=model, api_key=api_key, temperature=temperature)


def get_mock_generator() -> Callable[[str, str], dict]:
    """获取模拟生成函数（返回包含 content, usage, inference_time 的 dict）"""
    return create_llm_adapter("mock")


if __name__ == "__main__":
    # 测试模拟适配器
    print("Testing Mock Adapter:")
    mock_fn = get_mock_generator()
    
    for i in range(3):
        result = mock_fn("System prompt", "User prompt")
        print(f"\n--- Response {i+1} ---")
        print(f"Content: {result['content'][:200]}...")
        print(f"Usage: {result['usage']}")
        print(f"Inference time: {result['inference_time']:.3f}s")
