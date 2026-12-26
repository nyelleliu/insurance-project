"""Token-level streaming: child-graph LLM tokens reach the SSE caller.

The supervisor nests child graphs inside nodes, where LangGraph's
stream_mode="messages" does not propagate. _run_child forwards final
-answer tokens via get_stream_writer() (custom mode); internal LLM
calls (profile extraction etc.) must not leak.
"""

import asyncio
from typing import Iterator, TypedDict

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.graph import END, StateGraph

from supervisor_agent.graph import _run_child


class StreamingFake(BaseChatModel):
    text: str = "逐token流式回答"

    @property
    def _llm_type(self) -> str:
        return "fake-stream"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        chunks = list(self._stream(messages, stop=stop, run_manager=run_manager))
        content = "".join(c.message.content for c in chunks)
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=content))]
        )

    def _stream(
        self, messages, stop=None, run_manager: CallbackManagerForLLMRun = None, **kwargs
    ) -> Iterator[ChatGenerationChunk]:
        for ch in self.text:
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=ch))
            if run_manager:
                run_manager.on_llm_new_token(ch, chunk=chunk)
            yield chunk


class _State(TypedDict, total=False):
    messages: list
    final_answer: str


def _child_graph():
    def extract(state):
        StreamingFake(text='{"age":30}').invoke([HumanMessage(content="x")])
        return {}

    def generate(state):
        result = StreamingFake().invoke([HumanMessage(content="hi")])
        return {"final_answer": result.content}

    graph = StateGraph(_State)
    graph.add_node("extract_profile", extract)
    graph.add_node("generate_answer", generate)
    graph.set_entry_point("extract_profile")
    graph.add_edge("extract_profile", "generate_answer")
    graph.add_edge("generate_answer", END)
    return graph.compile()


def test_tokens_stream_through_supervisor_node():
    async def call_child(state):
        result = await _run_child(_child_graph(), state, {"configurable": {}})
        return {"final_answer": result.get("final_answer", "")}

    supervisor = StateGraph(_State)
    supervisor.add_node("call_knowledge_agent", call_child)
    supervisor.set_entry_point("call_knowledge_agent")
    supervisor.add_edge("call_knowledge_agent", END)
    graph = supervisor.compile()

    async def collect():
        deltas, final = [], ""
        async for mode, chunk in graph.astream(
            {"messages": []}, stream_mode=["custom", "values"]
        ):
            if mode == "custom":
                deltas.append(chunk["delta"])
            else:
                final = chunk.get("final_answer", final)
        return deltas, final

    deltas, final = asyncio.run(collect())
    # One delta per token of the final answer, nothing from extraction.
    assert "".join(deltas) == "逐token流式回答"
    assert len(deltas) == len("逐token流式回答")
    assert final == "逐token流式回答"
