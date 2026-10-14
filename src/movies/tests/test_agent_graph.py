from asgiref.sync import async_to_sync
from django.test import SimpleTestCase
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.types import Command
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


class ClarificationModel:
    def bind_tools(self, tools, response_format):
        return self

    async def ainvoke(self, messages):
        has_clarification = any(
            getattr(message, "content", None) == "Jaws" for message in messages
        )
        reply = Reply(
            needs_follow_up=not has_clarification,
            text="Which movie are you asking about?" if not has_clarification else "Jaws answer.",
        )
        return AIMessage(content="", additional_kwargs={"parsed": reply})


async def collect_states(agent):
    states = []
    async for state in agent.astream(
        {"messages": [{"role": "user", "content": "Question"}]},
        stream_mode="values",
        config={"configurable": {"thread_id": "test"}},
    ):
        states.append(state)
    return states


class MovieAgentGraphTests(SimpleTestCase):
    def test_final_model_response_becomes_structured_response(self):
        model = FinalReplyModel()
        agent = MovieAgent(model, [], "Use the corpus.", Reply, max_searches=3)

        states = async_to_sync(collect_states)(agent)

        self.assertEqual(model.response_format, Reply)
        self.assertEqual(states[-1]["structured_response"], {
            "needs_follow_up": False,
            "text": "Grounded answer.",
        })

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

    def test_follow_up_interrupt_resumes_with_the_clarification(self):
        agent = MovieAgent(ClarificationModel(), [], "Use the corpus.", Reply, max_searches=3)
        config = {"configurable": {"thread_id": "test"}}

        initial = async_to_sync(collect_states)(agent)
        interrupt = initial[-1]["__interrupt__"][0]
        self.assertEqual(interrupt.value, {"question": "Which movie are you asking about?"})

        async def resume():
            states = []
            async for state in agent.astream(
                Command(resume="Jaws"),
                stream_mode="values",
                config=config,
                reset_searches=False,
            ):
                states.append(state)
            return states

        resumed = async_to_sync(resume)()
        self.assertEqual(resumed[-1]["structured_response"], {
            "needs_follow_up": False,
            "text": "Jaws answer.",
        })
        self.assertTrue(any(
            getattr(message, "content", None) == "Jaws"
            for message in resumed[-1]["messages"]
        ))
        self.assertTrue(any(
            getattr(message, "content", None) == "Question"
            for message in resumed[-1]["messages"]
        ))
