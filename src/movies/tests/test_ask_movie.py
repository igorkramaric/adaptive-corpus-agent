from unittest.mock import AsyncMock, patch

from asgiref.sync import async_to_sync
from django.test import SimpleTestCase

from movies.agent import loop


class Message:
    def __init__(self, text, tool_calls=None, **attributes):
        self.text = text
        self.tool_calls = tool_calls or []
        for name, value in attributes.items():
            setattr(self, name, value)


class Session:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass


class Client:
    def session(self, name):
        self.name = name
        return Session()


class MovieAgent:
    def __init__(self):
        self.calls = []

    async def astream(self, state, stream_mode):
        messages = state["messages"]
        self.calls.append(messages)
        if len(self.calls) == 1:
            yield {"messages": messages + [Message(
                "Which movie are you asking about?",
                [{"id": "call-1", "name": "search_movies", "args": {"query": "production problems"}}],
            )]}
            yield {"messages": messages + [Message(
                "Which movie are you asking about?",
                [{"id": "call-1", "name": "search_movies", "args": {"query": "production problems"}}],
            ), Message("[]", name="search_movies", tool_call_id="call-1", status="success", artifact={
                "structured_content": {"result": []},
            }), Message("Which movie are you asking about?")], "structured_response": loop.AgentReply(
                needs_follow_up=True, text="Which movie are you asking about?",
            )}
            return
        yield {"messages": messages + [Message("Agent final answer.")], "structured_response": loop.AgentReply(
            needs_follow_up=False, text="Agent final answer.",
        )}


class AskMovieTests(SimpleTestCase):
    @patch("movies.agent.loop.MultiServerMCPClient", return_value=Client())
    @patch("movies.agent.loop.load_mcp_tools", new_callable=AsyncMock, return_value=[])
    def test_follow_up_preserves_history_and_prints_searches(self, load_tools, client):
        agent = MovieAgent()
        output = []
        with (
            patch("movies.agent.loop.create_agent", return_value=agent) as create_agent,
            patch("movies.agent.loop.ChatOpenAI") as chat_openai,
            patch("movies.agent.loop.AgentLoop._terminal_input", new_callable=AsyncMock, return_value="Jaws"),
        ):
            answer = async_to_sync(loop.AgentLoop("What went wrong during production?", output.append).run)()

        self.assertEqual(answer, "Agent final answer.")
        limit = create_agent.call_args.kwargs["middleware"][0]
        self.assertEqual((limit.tool_name, limit.run_limit, limit.exit_behavior), ("search_movies", 3, "continue"))
        self.assertIs(create_agent.call_args.kwargs["response_format"], loop.AgentReply)
        callback = chat_openai.call_args.kwargs["callbacks"][0]
        self.assertEqual(callback.model_name, loop.MODEL_NAME)
        self.assertEqual(len(agent.calls), 2)
        self.assertEqual(agent.calls[1][0]["content"], "What went wrong during production?")
        self.assertEqual(agent.calls[1][1].text, "Which movie are you asking about?")
        self.assertIn({"role": "user", "content": "Jaws"}, agent.calls[1])
        self.assertEqual(output, [
            "Search requested: {'query': 'production problems'}",
            "Search completed: 0 results.",
            "Agent: Which movie are you asking about?",
            "Agent: Agent final answer.",
        ])
