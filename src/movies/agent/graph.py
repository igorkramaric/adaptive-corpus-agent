import logging
from typing import NotRequired

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt


logger = logging.getLogger(__name__)


class AgentState(MessagesState):
    structured_response: NotRequired[dict]
    follow_up_feedback: NotRequired[str]
    procedural_memory_applied: NotRequired[bool]
    escalate_follow_up: NotRequired[bool]
    tentative_response: NotRequired[dict]
    candidate_procedure: NotRequired[dict | None]
    procedure_approval: NotRequired[str]


class MovieAgent:
    """A small LangGraph ReAct loop around dynamically discovered tools."""

    def __init__(
        self,
        model,
        tools,
        system_prompt,
        response_schema,
        max_searches,
        max_searches_total=7,
        apply_procedural_memory=None,
        should_escalate_follow_up=None,
        generate_procedure=None,
        save_procedure=None,
    ):
        self._model = model.bind_tools(tools, response_format=response_schema)
        self._system_prompt = system_prompt
        self._response_schema = response_schema
        self._max_searches = max_searches
        self._max_searches_total = max_searches_total
        self._searches_this_phase = 0
        self._searches_total = 0
        self._apply_procedural_memory = apply_procedural_memory
        self._should_escalate_follow_up = should_escalate_follow_up
        self._generate_procedure = generate_procedure
        self._save_procedure = save_procedure
        self._graph = self._build_graph(tools)

    async def astream(self, state, stream_mode, config, reset_searches=True):
        if reset_searches:
            self._searches_this_phase = 0
            self._searches_total = 0
        async for update in self._graph.astream(state, config, stream_mode=stream_mode):
            yield update

    def _build_graph(self, tools):
        graph = StateGraph(AgentState)

        graph.add_node("model", self._call_model)
        graph.add_node("decision", self._apply_decision)
        graph.add_node("escalation", self._check_escalation)
        graph.add_node("review_follow_up", self._review_follow_up)
        graph.add_node("resolve_feedback", self._resolve_feedback)
        graph.add_node("generate_procedure", self._generate_candidate)
        graph.add_node("approve_procedure", self._approve_candidate)
        graph.add_node("save_procedure", self._save_candidate)
        graph.add_node("continue_after_review", lambda state: {})
        graph.add_node("search_limit_reached", self._search_limit_reached)
        graph.add_node("clarify", self._request_clarification)
        graph.add_node("tools", ToolNode(tools, awrap_tool_call=self._limit_searches))

        graph.add_edge(START, "model")
        graph.add_conditional_edges(
            "model",
            self._after_model,
            {"tools": "tools", "decision": "decision"},
        )
        graph.add_edge("tools", "model")
        graph.add_edge("decision", "escalation")
        graph.add_conditional_edges(
            "escalation",
            self._after_escalation,
            {
                "review_follow_up": "review_follow_up",
                "clarify": "clarify",
                "search_limit_reached": "search_limit_reached",
                END: END,
            },
        )
        graph.add_edge("review_follow_up", "resolve_feedback")
        graph.add_conditional_edges(
            "resolve_feedback",
            self._after_feedback_learning,
            {"generate_procedure": "generate_procedure", "continue_after_review": "continue_after_review"},
        )
        graph.add_conditional_edges(
            "generate_procedure",
            lambda state: "approve_procedure" if state.get("candidate_procedure") else "continue_after_review",
            {"approve_procedure": "approve_procedure", "continue_after_review": "continue_after_review"},
        )
        graph.add_edge("approve_procedure", "save_procedure")
        graph.add_edge("save_procedure", "continue_after_review")
        graph.add_conditional_edges(
            "continue_after_review",
            self._after_feedback_resolution,
            {"clarify": "clarify", "search_limit_reached": "search_limit_reached", END: END},
        )
        graph.add_edge("search_limit_reached", END)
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
            return {"procedural_memory_applied": False}
        original_reply = self._response_schema.model_validate(state["structured_response"])
        reply = await self._apply_procedural_memory(original_reply, state["messages"])
        return {
            "structured_response": reply.model_dump(),
            "procedural_memory_applied": reply is not original_reply,
        }

    async def _check_escalation(self, state):
        if (
            state.get("procedural_memory_applied")
            or self._searches_total >= self._max_searches_total
            or self._should_escalate_follow_up is None
        ):
            return {"escalate_follow_up": False}
        reply = self._response_schema.model_validate(state["structured_response"])
        return {
            "escalate_follow_up": await self._should_escalate_follow_up(reply, state["messages"]),
        }

    def _after_escalation(self, state):
        if not state["structured_response"]["needs_follow_up"]:
            return END
        if self._searches_total >= self._max_searches_total:
            return "search_limit_reached"
        if state["escalate_follow_up"]:
            return "review_follow_up"
        return "clarify"

    @staticmethod
    def _review_follow_up(state):
        reply = state["structured_response"]
        feedback = interrupt({
            "kind": "follow_up_review",
            "question": "Should I use this tentative decision?",
            "tentative_decision": "FOLLOW_UP" if reply["needs_follow_up"] else "NO_FOLLOW_UP",
            "proposed_follow_up": reply["text"] if reply["needs_follow_up"] else None,
            "choices": ["yes", "no", "skip"],
        })
        return {
            "follow_up_feedback": feedback,
            "tentative_response": dict(reply),
            "candidate_procedure": None,
            "procedure_approval": "",
        }

    @staticmethod
    def _resolve_feedback(state):
        reply = state["structured_response"]
        feedback = state["follow_up_feedback"]
        tentative_needs_follow_up = reply["needs_follow_up"]
        needs_follow_up = {
            "yes": tentative_needs_follow_up,
            "no": not tentative_needs_follow_up,
            "skip": tentative_needs_follow_up,
        }[feedback]
        if needs_follow_up == tentative_needs_follow_up:
            text = reply["text"]
        elif needs_follow_up:
            text = "What movie or detail should I use to narrow the corpus search?"
        else:
            text = "I can’t answer that from the retrieved evidence."
        return {"structured_response": {
            **reply,
            "needs_follow_up": needs_follow_up,
            "text": text,
        }}

    def _after_feedback_learning(self, state):
        if state["follow_up_feedback"] in {"yes", "no"} and self._generate_procedure is not None:
            return "generate_procedure"
        return "continue_after_review"

    async def _generate_candidate(self, state):
        try:
            candidate = await self._generate_procedure(
                state["messages"],
                state["tentative_response"],
                state["structured_response"],
                state["follow_up_feedback"],
            )
            return {"candidate_procedure": candidate}
        except Exception:
            logger.exception("Procedural rule generation failed")
            return {"candidate_procedure": None}

    @staticmethod
    def _approve_candidate(state):
        approval = interrupt({
            "kind": "procedure_approval",
            "question": "Store this procedural rule?",
            "candidate": state["candidate_procedure"],
            "decision": (
                "FOLLOW_UP" if state["structured_response"]["needs_follow_up"] else "NO_FOLLOW_UP"
            ),
            "choices": ["approve", "reject"],
        })
        return {"procedure_approval": approval}

    async def _save_candidate(self, state):
        if state["procedure_approval"] != "approve" or self._save_procedure is None:
            return {}
        try:
            await self._save_procedure(
                state["candidate_procedure"],
                "FOLLOW_UP" if state["structured_response"]["needs_follow_up"] else "NO_FOLLOW_UP",
            )
        except Exception:
            logger.exception("Approved procedural rule could not be saved")
        return {}

    def _after_feedback_resolution(self, state):
        if not state["structured_response"]["needs_follow_up"]:
            return END
        if self._searches_total >= self._max_searches_total:
            return "search_limit_reached"
        return "clarify"

    @staticmethod
    def _search_limit_reached(state):
        reply = state["structured_response"]
        return {"structured_response": {
            **reply,
            "needs_follow_up": False,
            "text": "I can’t retrieve more evidence because this run has reached its search limit.",
        }}

    def _request_clarification(self, state):
        reply = state["structured_response"]
        clarification = interrupt({
            "kind": "clarification",
            "question": reply["text"],
        })
        self._searches_this_phase = 0
        return {"messages": [HumanMessage(content=clarification)]}

    async def _limit_searches(self, request, execute):
        if request.tool_call["name"] != "search_movies":
            return await execute(request)
        if (
            self._searches_total >= self._max_searches_total
            or self._searches_this_phase >= self._max_searches
        ):
            return ToolMessage(
                content="Tool call limit exceeded. Do not call 'search_movies' again.",
                name="search_movies",
                tool_call_id=request.tool_call["id"],
                status="error",
            )
        self._searches_this_phase += 1
        self._searches_total += 1
        return await execute(request)

    def _structured_response(self, response):
        return self._response_schema.model_validate(response.additional_kwargs["parsed"])
