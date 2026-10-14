from typing import NotRequired

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt


class AgentState(MessagesState):
    structured_response: NotRequired[dict]


class MovieAgent:
    """A small LangGraph ReAct loop around dynamically discovered tools."""

    def __init__(
        self,
        model,
        tools,
        system_prompt,
        response_schema,
        max_searches,
        apply_procedural_memory=None,
    ):
        self._model = model.bind_tools(tools, response_format=response_schema)
        self._system_prompt = system_prompt
        self._response_schema = response_schema
        self._max_searches = max_searches
        self._searches_used = 0
        self._apply_procedural_memory = apply_procedural_memory
        self._graph = self._build_graph(tools)

    async def astream(self, state, stream_mode, config, reset_searches=True):
        if reset_searches:
            self._searches_used = 0
        async for update in self._graph.astream(state, config, stream_mode=stream_mode):
            yield update

    def _build_graph(self, tools):
        graph = StateGraph(AgentState)

        graph.add_node("model", self._call_model)
        graph.add_node("decision", self._apply_decision)
        graph.add_node("clarify", self._request_clarification)
        graph.add_node("tools", ToolNode(tools, awrap_tool_call=self._limit_searches))

        graph.add_edge(START, "model")
        graph.add_conditional_edges(
            "model",
            self._after_model,
            {"tools": "tools", "decision": "decision"},
        )
        graph.add_edge("tools", "model")
        graph.add_conditional_edges(
            "decision",
            self._after_decision,
            {"clarify": "clarify", END: END},
        )
        graph.add_edge("clarify", "model")

        return graph.compile(checkpointer=InMemorySaver())

    async def _call_model(self, state):
        response = await self._model.ainvoke([
            SystemMessage(content=self._system_prompt),
            *state["messages"],
        ])
        update = {"messages": [response]}
        if not response.tool_calls:
            update["structured_response"] = self._structured_response(response).model_dump()
        return update

    @staticmethod
    def _after_model(state):
        if state["messages"][-1].tool_calls:
            return "tools"
        return "decision"

    async def _apply_decision(self, state):
        if self._apply_procedural_memory is None:
            return {}
        reply = await self._apply_procedural_memory(
            self._response_schema.model_validate(state["structured_response"]),
            state["messages"],
        )
        return {"structured_response": reply.model_dump()}

    @staticmethod
    def _after_decision(state):
        if state["structured_response"]["needs_follow_up"]:
            return "clarify"
        return END

    @staticmethod
    def _request_clarification(state):
        reply = state["structured_response"]
        clarification = interrupt({"question": reply["text"]})
        return {"messages": [HumanMessage(content=clarification)]}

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
