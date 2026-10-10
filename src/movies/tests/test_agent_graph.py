from asgiref.sync import async_to_sync
from django.test import SimpleTestCase
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import BaseModel
from types import SimpleNamespace
from unittest.mock import patch

from movies.agent.graph import MovieAgent
from movies.agent.loop import SYSTEM_PROMPT


class Reply(BaseModel):
    needs_follow_up: bool
    text: str


class FinalReplyModel:
    def bind_tools(self, tools, response_format):
        self.tools = tools
        self.response_format = response_format
        return self

    async def ainvoke(self, messages):
        self.messages = messages
        return AIMessage(content="", additional_kwargs={"parsed": Reply(
            needs_follow_up=False, text="Grounded answer.",
        )})


class SearchModel:
    def bind_tools(self, tools, response_format):
        return self

    async def ainvoke(self, messages):
        results = [message for message in messages if isinstance(message, ToolMessage)]
        if len(results) < 4:
            return AIMessage(content="", tool_calls=[{
                "name": "search_movies",
                "args": {"query": "Jaws"},
                "id": f"call-{len(results) + 1}",
            }])
        return AIMessage(content="", additional_kwargs={"parsed": Reply(
            needs_follow_up=False, text="Grounded answer.",
        )})


async def collect_states(agent):
    states = []
    async for state in agent.astream(
        {"messages": [{"role": "user", "content": "Question"}]},
        stream_mode="values",
    ):
        states.append(state)
    return states


class MovieAgentGraphTests(SimpleTestCase):
    def test_final_model_response_becomes_structured_response(self):
        model = FinalReplyModel()
        agent = MovieAgent(model, [], "Use the corpus.", Reply, max_searches=3)

        states = async_to_sync(collect_states)(agent)

        self.assertEqual(model.response_format, Reply)
        self.assertEqual(states[-1]["structured_response"], Reply(
            needs_follow_up=False,
            text="Grounded answer.",
        ))

    def test_search_limit_blocks_the_fourth_tool_call(self):
        calls = []

        @tool
        async def search_movies(query: str):
            """Search the movie corpus."""
            calls.append(query)
            return "result"

        agent = MovieAgent(SearchModel(), [search_movies], "Use the corpus.", Reply, max_searches=3)
        with patch("movies.agent.graph.retrieve_procedures", return_value=[]):
            states = async_to_sync(collect_states)(agent)
        messages = states[-1]["messages"]
        blocked = next(message for message in messages if (
            isinstance(message, ToolMessage) and message.tool_call_id == "call-4"
        ))

        self.assertEqual(calls, ["Jaws", "Jaws", "Jaws"])
        self.assertEqual(blocked.status, "error")
        self.assertEqual(blocked.content, "Tool call limit exceeded. Do not call 'search_movies' again.")

    def test_empty_memory_does_not_change_follow_up_decision_prompt(self):
        model = FinalReplyModel()
        agent = MovieAgent(model, [], SYSTEM_PROMPT, Reply, max_searches=3)
        state = {"messages": [
            HumanMessage(content="Tell me about an unknown director."),
            ToolMessage(content="[]", tool_call_id="call-1"),
        ]}

        with self.assertLogs("movies.agent.graph", level="INFO") as logs:
            with patch("movies.agent.graph.retrieve_procedures", return_value=[]) as retrieve:
                async_to_sync(agent._call_model)(state)

        self.assertEqual(model.messages, [
            SystemMessage(content=SYSTEM_PROMPT),
            *state["messages"],
        ])
        retrieve.assert_called_once()
        query, limit = retrieve.call_args.args
        self.assertIn("unknown director", query)
        self.assertIn("[]", query)
        self.assertIn("Follow-up decision context", query)
        self.assertEqual(limit, 3)
        self.assertIn("Procedural memory: 0 retrieved.", logs.output[0])

    def test_relevant_procedure_is_provided_as_conditional_guidance(self):
        model = FinalReplyModel()
        agent = MovieAgent(model, [], "Use the corpus.", Reply, max_searches=3)
        state = {"messages": [
            HumanMessage(content="Tell me about an unknown director."),
            ToolMessage(content="Retrieved documents mention the director only incidentally.", tool_call_id="call-1"),
        ]}
        memory = SimpleNamespace(value={
            "situation": "The documents mention an entity incidentally.",
            "procedure": "Do not retry solely because the name appears incidentally.",
            "metadata": {"decision": "NO_FOLLOW_UP"},
        }, key="memory-123")

        with patch("movies.agent.graph.retrieve_procedures", return_value=[memory]):
            async_to_sync(agent._call_model)(state)

        guidance = model.messages[1]
        self.assertIsInstance(guidance, SystemMessage)
        self.assertIn("Memory ID: memory-123", guidance.content)
        self.assertIn("Situation: The documents mention an entity incidentally.", guidance.content)
        self.assertIn("Do not retry solely", guidance.content)
        self.assertIn("Approved decision: NO_FOLLOW_UP", guidance.content)
        self.assertIn("determine whether", guidance.content)
        self.assertIn("Otherwise, use the default follow-up policy", guidance.content)
        self.assertIn("may override this default", SYSTEM_PROMPT)

    def test_memory_retrieval_failure_uses_base_prompt(self):
        model = FinalReplyModel()
        agent = MovieAgent(model, [], "Use the corpus.", Reply, max_searches=3)
        state = {"messages": [
            HumanMessage(content="Question"),
            ToolMessage(content="Result", tool_call_id="call-1"),
        ]}

        with self.assertLogs("movies.agent.graph", level="ERROR"):
            with patch("movies.agent.graph.retrieve_procedures", side_effect=RuntimeError("offline")):
                async_to_sync(agent._call_model)(state)

        self.assertEqual(len(model.messages), 3)
