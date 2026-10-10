from asgiref.sync import async_to_sync
from django.test import SimpleTestCase
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import BaseModel

from movies.agent.graph import MovieAgent


class Reply(BaseModel):
    needs_follow_up: bool
    text: str


class FinalReplyModel:
    def bind_tools(self, tools, response_format):
        self.tools = tools
        self.response_format = response_format
        return self

    async def ainvoke(self, messages):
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
        states = async_to_sync(collect_states)(agent)
        messages = states[-1]["messages"]
        blocked = next(message for message in messages if (
            isinstance(message, ToolMessage) and message.tool_call_id == "call-4"
        ))

        self.assertEqual(calls, ["Jaws", "Jaws", "Jaws"])
        self.assertEqual(blocked.status, "error")
        self.assertEqual(blocked.content, "Tool call limit exceeded. Do not call 'search_movies' again.")
