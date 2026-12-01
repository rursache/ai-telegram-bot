from __future__ import annotations

import base64
import datetime
import logging
from abc import ABC, abstractmethod

import openai
import anthropic

FALLBACK_BETA = "server-side-fallback-2026-07-01"
REFUSAL_MESSAGE = "Sorry, I can't help with that one."


def _image_media_type(data: bytes) -> str:
    if data.startswith(b"\x89PNG"):
        return "image/png"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


class AIHelper(ABC):

    def __init__(self, config: dict):
        self.config = config
        self.conversations: dict[int, list] = {}
        self.last_updated: dict[int, datetime.datetime] = {}
        self.system_prompt = (
            f"{config['assistant_prompt']}\n\n"
            f"[Provider: {config['provider']}, Model: {config['model']}]"
        )

    def _prepare_chat(self, chat_id: int):
        if chat_id not in self.conversations or self._max_age_reached(chat_id):
            self.reset_chat_history(chat_id)
        self.last_updated[chat_id] = datetime.datetime.now()

    async def get_chat_response(self, chat_id: int, query: str):
        self._prepare_chat(chat_id)

        if len(self.conversations[chat_id]) > self.config['max_history_size']:
            logging.info(f'Chat history for chat ID {chat_id} is too long. Summarising...')
            try:
                summary = await self._summarise(self.conversations[chat_id][:-1])
                self.reset_chat_history(chat_id)
                self._add_to_history(chat_id, role="user", content="Summarise our conversation")
                self._add_to_history(chat_id, role="assistant", content=summary)
            except Exception as e:
                logging.warning(f'Error while summarising: {e}. Trimming history instead.')
                self.conversations[chat_id] = self.conversations[chat_id][-self.config['max_history_size']:]

        self._add_to_history(chat_id, role="user", content=query)

        async for content, tokens in self._stream_response(chat_id):
            yield content, tokens

    @abstractmethod
    async def _stream_response(self, chat_id: int):
        ...

    @abstractmethod
    async def _summarise(self, conversation: list) -> str:
        ...

    @abstractmethod
    async def interpret_image(self, chat_id: int, fileobj, prompt: str | None = None):
        ...

    async def transcribe(self, filename: str) -> str | None:
        return None

    def supports_transcription(self) -> bool:
        return False

    def reset_chat_history(self, chat_id: int, content: str = ''):
        self.conversations[chat_id] = []

    def _max_age_reached(self, chat_id: int) -> bool:
        if chat_id not in self.last_updated:
            return False
        max_age = self.config['max_conversation_age_minutes']
        return self.last_updated[chat_id] < datetime.datetime.now() - datetime.timedelta(minutes=max_age)

    def _add_to_history(self, chat_id: int, role: str, content: str | list):
        self.conversations[chat_id].append({"role": role, "content": content})

    @staticmethod
    def _as_text(content: str | list) -> str:
        if isinstance(content, str):
            return content
        return " ".join(part['text'] if part.get('type') == 'text' else '[image]' for part in content)

    def _summary_prompt(self, conversation: list) -> str:
        conv_text = "\n".join([f"{m['role']}: {self._as_text(m['content'])}" for m in conversation])
        return f"Summarize this conversation in 700 characters or less:\n\n{conv_text}"


class OpenAIHelper(AIHelper):

    def __init__(self, config: dict):
        super().__init__(config)
        self.client = openai.AsyncOpenAI(api_key=config['api_key'])

    def supports_transcription(self) -> bool:
        return True

    async def transcribe(self, filename: str) -> str | None:
        with open(filename, "rb") as audio:
            result = await self.client.audio.transcriptions.create(model=self.config['transcription_model'], file=audio)
            return result.text

    def _options(self) -> dict:
        return {'reasoning_effort': self.config['effort']} if self.config['effort'] else {}

    async def _stream(self, chat_id: int, messages: list):
        stream = await self.client.chat.completions.create(
            model=self.config['model'],
            messages=messages,
            max_completion_tokens=self.config['max_tokens'],
            stream=True,
            **self._options(),
        )
        answer = ''
        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                answer += delta.content
                yield answer, 'not_finished'

        self._add_to_history(chat_id, role="assistant", content=answer.strip())
        yield answer.strip(), '0'

    async def _stream_response(self, chat_id: int):
        messages = [{"role": "system", "content": self.system_prompt}] + self.conversations[chat_id]
        async for content, tokens in self._stream(chat_id, messages):
            yield content, tokens

    async def _summarise(self, conversation: list) -> str:
        response = await self.client.chat.completions.create(
            model=self.config['model'],
            messages=[{"role": "user", "content": self._summary_prompt(conversation)}],
            **self._options(),
        )
        return response.choices[0].message.content.strip()

    async def interpret_image(self, chat_id: int, fileobj, prompt: str | None = None):
        prompt = prompt or self.config['vision_prompt']
        data = fileobj.getvalue()
        image_url = f"data:{_image_media_type(data)};base64,{base64.b64encode(data).decode('utf-8')}"

        self._prepare_chat(chat_id)
        self._add_to_history(chat_id, role="user", content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": image_url}},
        ])
        async for content, tokens in self._stream_response(chat_id):
            yield content, tokens


class AnthropicHelper(AIHelper):

    def __init__(self, config: dict):
        super().__init__(config)
        self.client = anthropic.AsyncAnthropic(api_key=config['api_key'])

    def _options(self) -> dict:
        options = {}
        if self.config['effort']:
            options['output_config'] = {'effort': self.config['effort']}
        if self.config['fallbacks']:
            options['betas'] = [FALLBACK_BETA]
            options['fallbacks'] = self.config['fallbacks']
        return options

    async def _stream(self, chat_id: int, messages: list, system: str | None = None):
        params = dict(
            model=self.config['model'],
            max_tokens=self.config['max_tokens'],
            messages=messages,
            **self._options(),
        )
        if system:
            params['system'] = system

        answer = ''
        async with self.client.beta.messages.stream(**params) as stream:
            async for event in stream:
                if event.type == 'content_block_start' and getattr(event.content_block, 'type', None) == 'fallback':
                    answer = ''
                elif event.type == 'content_block_delta' and event.delta.type == 'text_delta':
                    answer += event.delta.text
                    yield answer, 'not_finished'
            message = await stream.get_final_message()

        if message.stop_reason == 'refusal':
            category = message.stop_details.category if message.stop_details else None
            logging.warning(f'Request refused by {message.model} (category: {category})')
            answer = f"{answer.strip()}\n\n{REFUSAL_MESSAGE}" if answer.strip() else REFUSAL_MESSAGE

        self._add_to_history(chat_id, role="assistant", content=answer.strip())
        yield answer.strip(), str(message.usage.output_tokens)

    async def _stream_response(self, chat_id: int):
        async for content, tokens in self._stream(chat_id, self.conversations[chat_id], self.system_prompt):
            yield content, tokens

    async def _summarise(self, conversation: list) -> str:
        response = await self.client.beta.messages.create(
            model=self.config['model'],
            max_tokens=self.config['max_tokens'],
            messages=[{"role": "user", "content": self._summary_prompt(conversation)}],
            **self._options(),
        )
        if response.stop_reason == 'refusal':
            raise RuntimeError('summary request was refused')
        summary = "".join(block.text for block in response.content if block.type == 'text').strip()
        if not summary:
            raise RuntimeError('summary response had no text')
        return summary

    async def interpret_image(self, chat_id: int, fileobj, prompt: str | None = None):
        prompt = prompt or self.config['vision_prompt']
        data = fileobj.getvalue()

        self._prepare_chat(chat_id)
        self._add_to_history(chat_id, role="user", content=[
            {"type": "text", "text": prompt},
            {"type": "image", "source": {
                "type": "base64",
                "media_type": _image_media_type(data),
                "data": base64.b64encode(data).decode('utf-8'),
            }},
        ])
        async for text, tokens in self._stream_response(chat_id):
            yield text, tokens


def create_ai_helper(config: dict) -> AIHelper:
    provider = config['provider']
    if provider == 'openai':
        return OpenAIHelper(config)
    elif provider == 'anthropic':
        return AnthropicHelper(config)
    else:
        raise ValueError(f"Unknown provider: {provider}. Use 'openai' or 'anthropic'.")
