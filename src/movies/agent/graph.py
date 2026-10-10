import logging
from typing import NotRequired

from asgiref.sync import sync_to_async
from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from movies.procedural_memory import retrieve_procedures


logger = logging.getLogger(__name__)


class AgentState(MessagesState):
    structured_response: NotRequired[object]


class MovieAgent:
    """A small LangGraph ReAct loop around dynamically discovered tools."""

    def __init__(self, model, tools, system_prompt, response_schema, max_searches):
        self._model = model.bind_tools(tools, response_format=response_schema)
        self._system_prompt = system_prompt
        self._response_schema = response_schema
        self._max_searches = max_searches
        self._searches_used = 0
        self._graph = self._build_graph(tools)

    async def astream(self, state, stream_mode):
        self._searches_used = 0
        async for update in self._graph.astream(state, stream_mode=stream_mode):
            yield update

    def _build_graph(self, tools):
        graph = StateGraph(AgentState)
        graph.add_node("model", self._call_model)
        graph.add_node("tools", ToolNode(tools, awrap_tool_call=self._limit_searches))
        graph.add_edge(START, "model")
        graph.add_conditional_edges("model", tools_condition, {"tools": "tools", END: END})
        graph.add_edge("tools", "model")
        return graph.compile()

    async def _call_model(self, state):
        messages = [SystemMessage(content=self._system_prompt), *state["messages"]]
        try:
            memories = await sync_to_async(retrieve_procedures, thread_sensitive=False)(
                self._memory_query(state["messages"]), 3,
            )
        except Exception:
            logger.exception("Procedural memory retrieval failed")
            memories = []
        logger.info("Procedural memory: %d retrieved.", len(memories))
        if memories:
            guidance = "\n".join(
                "\n".join([
                    f"Memory ID: {item.key}",
                    f"Situation: {item.value['situation']}",
                    f"Procedure: {item.value['procedure']}",
                    f"Approved decision: {item.value.get('metadata', {}).get('decision')}",
                ])
                for item in memories
            )
            messages.insert(1, SystemMessage(content=(
                "Retrieved procedural memories follow. For each memory, determine whether "
                "its situation and procedure apply to the current question and retrieved "
                "evidence. If an approved decision applies, use it for needs_follow_up. "
                "Otherwise, use the default follow-up policy in the system prompt. Do not "
                f"use these memories to change retrieval or answer generation.\n\n{guidance}"
            )))
        response = await self._model.ainvoke(messages)
        update = {"messages": [response]}
        if not response.tool_calls:
            update["structured_response"] = self._structured_response(response)
        return update

    @staticmethod
    def _memory_query(messages):
        contents = "\n".join(
            str(getattr(message, "content", message)) for message in messages
        )
        return (
            "Follow-up decision context: determine whether another retrieval attempt or a "
            "clarifying question would help answer the user's request.\n"
            f"Conversation and retrieved results:\n{contents}"
        )

    async def _limit_searches(self, request, execute):
        if request.tool_call["name"] != "search_movies":
            return await execute(request)
        if self._searches_used >= self._max_searches:
            return ToolMessage(
                content="Tool call limit exceeded. Do not call 'search_movies' again.",
                name="search_movies",
                tool_call_id=request.tool_call["id"],
                status="error",
            )
        self._searches_used += 1
        return await execute(request)

    def _structured_response(self, response):
        return self._response_schema.model_validate(response.additional_kwargs["parsed"])
