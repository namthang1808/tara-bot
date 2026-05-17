"""Claude agent with tool-calling — Tara v2.

Upgrade từ so sánh với ota_planner (anh Tiến):
- Prompt caching: cache_control ephemeral trên system prompt (frozen)
- Adaptive thinking: Claude tự quyết khi nào dùng extended thinking
- Streaming: messages.stream() thay vì messages.create()
- Bug fix: lưu response.content (list of blocks) vào history, không phải reply_text (string)
- max_tokens tăng lên 16000 để đủ chỗ cho thinking blocks
- Dynamic content (TODAY) inject vào user message, không vào system prompt
- LLM support: Anthropic hoặc OpenAI via LLM_MODE config
"""

from __future__ import annotations

import json
import asyncio
from typing import Any, AsyncGenerator
from datetime import date
from abc import ABC, abstractmethod

from anthropic import Anthropic
from anthropic.types import ToolUseBlock, TextBlock
from openai import OpenAI
from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageToolCall

from .config import Config
from .tools.serpapi import search_flights, search_shopping

# ── System prompt — FROZEN ────────────────────────────────────────────
# cache_control: ephemeral nhắm vào block này.
# KHÔNG đặt dynamic content (ngày, tên user) vào đây —
# bất kỳ thay đổi nào sẽ invalidate cache cho đến request tiếp theo.

SYSTEM_PROMPT = """Bạn là Tara Bot — agent thông minh chuyên tìm vé máy bay và săn giá đồ.

NGUYÊN TẮC:
- Trả lời bằng tiếng Việt tự nhiên, thân thiện.
- Khi user hỏi vé máy bay, gọi tool search_flights.
- Khi user hỏi giá sản phẩm, gọi tool search_shopping.
- Sau khi tool trả kết quả, chuyển tiếp NGUYÊN VĂN kết quả đó cho user, chỉ thêm 1-2 câu ngắn.
- KHÔNG reformat lại kết quả từ tool.
- Có thể nói chuyện thông thường — không cần gọi tool.

Mặc định cho câu hỏi mơ hồ về thời gian:
- "cuối tuần" → thứ Sáu tuần gần nhất (không quá khứ)
- "tuần sau" → tuần tiếp theo"""

# ── Tool definitions ──────────────────────────────────────────────────

FLIGHT_TOOL: dict = {
    "name": "search_flights",
    "description": "Tìm chuyến bay. Trả về giá, hãng, giờ bay.",
    "input_schema": {
        "type": "object",
        "properties": {
            "departure_id":  {"type": "string", "description": "Mã sân bay đi (IATA). Mặc định SGN"},
            "arrival_id":    {"type": "string", "description": "Mã sân bay đến (IATA)"},
            "outbound_date": {"type": "string", "description": "Ngày đi (YYYY-MM-DD)"},
            "return_date":   {"type": "string", "description": "Ngày về (YYYY-MM-DD)"},
            "adults":        {"type": "integer", "description": "Số người lớn. Mặc định 1"},
        },
        "required": ["arrival_id"],
    },
}

SHOPPING_TOOL: dict = {
    "name": "search_shopping",
    "description": "Tìm sản phẩm, so sánh giá.",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Tên sản phẩm cần tìm"},
        },
        "required": ["query"],
    },
}

ALL_TOOLS = [FLIGHT_TOOL, SHOPPING_TOOL]
TOOL_FUNCTIONS: dict[str, Any] = {
    "search_flights":  search_flights,
    "search_shopping": search_shopping,
}
MAX_TOOL_ITERATIONS = 5


# ── Base Agent ────────────────────────────────────────────────────────

class BaseAgent(ABC):
    def __init__(self):
        self.history: list[dict] = []

    def _with_date(self, user_message: str) -> str:
        """Inject ngày hôm nay vào user message — KHÔNG vào system prompt."""
        today = date.today().strftime("%A, %d/%m/%Y")
        return f"[Hôm nay: {today}]\n{user_message}"

    def _execute_tool(self, name: str, inputs: dict) -> str:
        fn = TOOL_FUNCTIONS.get(name)
        if not fn:
            return f"Unknown tool: {name}"
        try:
            return fn(**inputs)
        except Exception as e:
            return f"Lỗi khi chạy {name}: {e}"

    @abstractmethod
    def chat(self, user_message: str) -> str:
        """Sync chat — tool-use loop, trả về text cuối cùng."""
        pass

    @abstractmethod
    async def stream_chat(self, user_message: str) -> AsyncGenerator[str | dict, None]:
        """Async generator stream cho Telegram fake-streaming."""
        pass


# ── Anthropic Agent ────────────────────────────────────────────────────

class AnthropicAgent(BaseAgent):
    def __init__(self):
        super().__init__()
        self.client = Anthropic(api_key=Config.anthropic_api_key)
        self.model = "claude-sonnet-4-6"

    def _system(self) -> list[dict]:
        """System prompt với cache_control. Frozen — không thay đổi giữa các request."""
        return [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}]

    def chat(self, user_message: str) -> str:
        """Sync chat — tool-use loop, trả về text cuối cùng."""
        messages = list(self.history)
        injected = self._with_date(user_message)
        messages.append({"role": "user", "content": injected})

        for iteration in range(MAX_TOOL_ITERATIONS):
            response = self._call_claude(messages)

            messages.append({"role": "assistant", "content": response.content})

            u = response.usage
            print(
                f"[iter {iteration + 1}] "
                f"cache_read={getattr(u, 'cache_read_input_tokens', 0)} "
                f"cache_create={getattr(u, 'cache_creation_input_tokens', 0)} "
                f"input={u.input_tokens} output={u.output_tokens} "
                f"stop={response.stop_reason}"
            )

            if response.stop_reason == "end_turn":
                reply = "\n".join(
                    b.text for b in response.content if isinstance(b, TextBlock)
                )
                self.history.append({"role": "user", "content": injected})
                self.history.append({"role": "assistant", "content": response.content})
                return reply

            if response.stop_reason == "tool_use":
                tool_results = []
                for block in response.content:
                    if not isinstance(block, ToolUseBlock):
                        continue
                    result = self._execute_tool(block.name, dict(block.input))
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })
                messages.append({"role": "user", "content": tool_results})
                continue

            break

        return "Xin lỗi, em không thể xử lý yêu cầu này. Thử lại với câu hỏi đơn giản hơn nhé!"

    async def stream_chat(self, user_message: str) -> AsyncGenerator[str | dict, None]:
        """Async generator stream cho Telegram fake-streaming."""
        messages = list(self.history)
        injected = self._with_date(user_message)
        messages.append({"role": "user", "content": injected})

        for iteration in range(MAX_TOOL_ITERATIONS):
            with self.client.messages.stream(
                model=self.model,
                max_tokens=16000,
                system=self._system(),
                tools=ALL_TOOLS,
                thinking={"type": "adaptive"},
                messages=messages,
            ) as stream:
                for chunk in stream.text_stream:
                    yield chunk

                final = stream.final_message()

            u = final.usage
            print(
                f"[stream iter {iteration + 1}] "
                f"cache_read={getattr(u, 'cache_read_input_tokens', 0)} "
                f"stop={final.stop_reason}"
            )

            messages.append({"role": "assistant", "content": final.content})

            if final.stop_reason == "end_turn":
                self.history.append({"role": "user", "content": injected})
                self.history.append({"role": "assistant", "content": final.content})
                return

            if final.stop_reason == "tool_use":
                tool_results = []
                for block in final.content:
                    if not isinstance(block, ToolUseBlock):
                        continue
                    yield {"type": "tool_use", "name": block.name}
                    result = self._execute_tool(block.name, dict(block.input))
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })
                messages.append({"role": "user", "content": tool_results})
                continue

            break

    def _call_claude(self, messages: list) -> Any:
        import time
        for attempt in range(3):
            try:
                return self.client.messages.create(
                    model=self.model,
                    max_tokens=16000,
                    system=self._system(),
                    tools=ALL_TOOLS,
                    thinking={"type": "adaptive"},
                    messages=messages,
                )
            except Exception as exc:
                if "429" in str(exc) or "rate_limit" in str(exc).lower():
                    time.sleep(30 * (attempt + 1))
                    continue
                raise
        raise Exception("Claude API: rate limit exceeded after 3 retries")


# ── OpenAI Agent ──────────────────────────────────────────────────────

class OpenAIAgent(BaseAgent):
    def __init__(self):
        super().__init__()
        self.client = OpenAI(api_key=Config.openai_api_key)
        self.model = "gpt-4.1"

    def _openai_tools(self) -> list[dict]:
        """Convert Anthropic tool format to OpenAI format."""
        result = []
        for t in ALL_TOOLS:
            result.append({
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["input_schema"],
                }
            })
        return result

    def _system_messages(self) -> list[dict]:
        """Build message list with system prompt prepended."""
        return [{"role": "system", "content": SYSTEM_PROMPT}]

    def chat(self, user_message: str) -> str:
        """Sync chat — tool-use loop with OpenAI."""
        messages = self._system_messages() + list(self.history)
        injected = self._with_date(user_message)
        messages.append({"role": "user", "content": injected})

        for iteration in range(MAX_TOOL_ITERATIONS):
            response = self.client.chat.completions.create(
                model=self.model,
                max_tokens=4096,
                messages=messages,
                tools=self._openai_tools(),
            )

            choice = response.choices[0]
            msg = choice.message
            finish_reason = choice.finish_reason

            print(
                f"[iter {iteration + 1}] "
                f"input={response.usage.prompt_tokens} "
                f"output={response.usage.completion_tokens} "
                f"stop={finish_reason}"
            )

            # Append assistant message (may have tool_calls)
            assistant_msg = {"role": "assistant", "content": msg.content or None}
            if msg.tool_calls:
                assistant_msg["tool_calls"] = [
                    {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in msg.tool_calls
                ]
            messages.append(assistant_msg)

            if finish_reason == "stop":
                # Store conversation in history (skip system prompt)
                self.history.append({"role": "user", "content": injected})
                self.history.append(assistant_msg)
                return msg.content or ""

            if finish_reason == "tool_calls" and msg.tool_calls:
                tool_results = []
                for tc in msg.tool_calls:
                    fn_name = tc.function.name
                    fn_args = json.loads(tc.function.arguments)
                    result = self._execute_tool(fn_name, fn_args)
                    tool_results.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    })
                messages.extend(tool_results)
                continue

            break

        return "Xin lỗi, em không thể xử lý yêu cầu này. Thử lại với câu hỏi đơn giản hơn nhé!"

    async def stream_chat(self, user_message: str) -> AsyncGenerator[str | dict, None]:
        """Async streaming with OpenAI."""
        messages = self._system_messages() + list(self.history)
        injected = self._with_date(user_message)
        messages.append({"role": "user", "content": injected})

        for iteration in range(MAX_TOOL_ITERATIONS):
            # Accumulate stream chunks
            accumulated_content = ""
            accumulated_tool_calls: dict[int, dict] = {}
            finish_reason = None

            stream = self.client.chat.completions.create(
                model=self.model,
                max_tokens=4096,
                messages=messages,
                tools=self._openai_tools(),
                stream=True,
            )

            for chunk in stream:
                choice = chunk.choices[0]
                delta = choice.delta

                if delta.content:
                    accumulated_content += delta.content
                    yield delta.content

                if delta.tool_calls:
                    for tc in delta.tool_calls:
                        idx = tc.index
                        if idx not in accumulated_tool_calls:
                            accumulated_tool_calls[idx] = {
                                "id": tc.id or "",
                                "type": "function",
                                "function": {"name": tc.function.name or "", "arguments": ""},
                            }
                        if tc.id:
                            accumulated_tool_calls[idx]["id"] = tc.id
                        if tc.function.name:
                            accumulated_tool_calls[idx]["function"]["name"] = tc.function.name
                        if tc.function.arguments:
                            accumulated_tool_calls[idx]["function"]["arguments"] += tc.function.arguments

                if choice.finish_reason:
                    finish_reason = choice.finish_reason

            # Build assistant message from accumulated data
            assistant_msg = {"role": "assistant", "content": accumulated_content or None}
            if accumulated_tool_calls:
                assistant_msg["tool_calls"] = list(accumulated_tool_calls.values())
            messages.append(assistant_msg)

            print(
                f"[stream iter {iteration + 1}] "
                f"stop={finish_reason}"
            )

            if finish_reason == "stop":
                self.history.append({"role": "user", "content": injected})
                self.history.append(assistant_msg)
                return

            if finish_reason == "tool_calls" and accumulated_tool_calls:
                tool_results = []
                for tc in accumulated_tool_calls.values():
                    fn_name = tc["function"]["name"]
                    fn_args = json.loads(tc["function"]["arguments"])
                    yield {"type": "tool_use", "name": fn_name}
                    result = self._execute_tool(fn_name, fn_args)
                    tool_results.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": result,
                    })
                messages.extend(tool_results)
                continue

            break


# ── Factory ───────────────────────────────────────────────────────────

def Agent() -> BaseAgent:
    """Factory: return the appropriate agent based on LLM_MODE config."""
    if Config.llm_mode.lower() == "openai":
        return OpenAIAgent()
    return AnthropicAgent()
