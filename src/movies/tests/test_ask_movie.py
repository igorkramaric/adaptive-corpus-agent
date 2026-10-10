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


class Tool:
    def __init__(self, name):
        self.name = name


class AskMovieTests(SimpleTestCase):
    @patch("movies.agent.loop.load_mcp_tools", new_callable=AsyncMock)
    def test_agent_only_loads_the_existing_pgvector_tool(self, load_tools):
        legacy_tool = Tool("search_movies")
        load_tools.return_value = [
            Tool("search_movies_pgvector"), Tool("search_movies_weaviate"), legacy_tool,
        ]

        with (
            patch("movies.agent.loop.ChatOpenAI"),
            patch("movies.agent.loop.MovieAgent") as movie_agent,
        ):
            async_to_sync(loop.AgentLoop("Question")._create_agent)(Session())

        self.assertEqual(movie_agent.call_args.args[1], [legacy_tool])

    @patch("movies.agent.loop.MultiServerMCPClient", return_value=Client())
    @patch("movies.agent.loop.load_mcp_tools", new_callable=AsyncMock, return_value=[])
    def test_one_turn_returns_a_follow_up_without_reading_terminal_input(self, load_tools, client):
        output = []
        with (
            patch("movies.agent.loop.MovieAgent", return_value=MovieAgent()),
            patch("movies.agent.loop.ChatOpenAI"),
            patch("movies.agent.loop.AgentLoop._terminal_input", new_callable=AsyncMock) as input_,
        ):
            reply = async_to_sync(
                loop.AgentLoop("What happened during filming?", output.append).run_one_turn
            )()

        self.assertTrue(reply.needs_follow_up)
        self.assertEqual(reply.text, "Which movie are you asking about?")
        input_.assert_not_awaited()

    @patch("movies.agent.loop.MultiServerMCPClient", return_value=Client())
    @patch("movies.agent.loop.load_mcp_tools", new_callable=AsyncMock, return_value=[])
    def test_follow_up_preserves_history_and_prints_searches(self, load_tools, client):
        agent = MovieAgent()
        output = []
        with (
            patch("movies.agent.loop.MovieAgent", return_value=agent) as movie_agent,
            patch("movies.agent.loop.ChatOpenAI") as chat_openai,
            patch("movies.agent.loop.AgentLoop._terminal_input", new_callable=AsyncMock, return_value="Jaws"),
        ):
            answer = async_to_sync(loop.AgentLoop("What went wrong during production?", output.append).run)()

        self.assertEqual(answer, "Agent final answer.")
        self.assertEqual(movie_agent.call_args.kwargs["response_schema"], loop.AgentReply)
        self.assertEqual(movie_agent.call_args.kwargs["max_searches"], loop.MAX_SEARCHES_PER_TURN)
        callback = chat_openai.call_args.kwargs["callbacks"][0]
        self.assertEqual(callback.model_name, loop.MODEL_NAME)
        self.assertEqual(chat_openai.call_args.kwargs["temperature"], 0)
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
