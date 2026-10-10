from typing import NotRequired

from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition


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
        response = await self._model.ainvoke([
            SystemMessage(content=self._system_prompt),
            *state["messages"],
        ])
        update = {"messages": [response]}
        if not response.tool_calls:
            update["structured_response"] = self._structured_response(response)
        return update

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
