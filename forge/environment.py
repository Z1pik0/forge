from abc import ABC, abstractmethod

from openai.types.chat import ChatCompletionMessageToolCallUnion


class Environment(ABC):
    """An active task session used by the agent."""

    @property
    @abstractmethod
    def instruction(self) -> str: ...

    @abstractmethod
    def execute_tool(self, call: ChatCompletionMessageToolCallUnion) -> str: ...

    @abstractmethod
    def task_completed(self) -> bool: ...
