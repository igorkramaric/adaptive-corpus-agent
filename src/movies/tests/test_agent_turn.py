from asgiref.sync import async_to_sync
from django.test import SimpleTestCase

from movies.agent.turn import AgentTurn


class Message:
    def __init__(self, content, tool_calls=None, **attributes):
        self.content = content
        self.tool_calls = tool_calls or []
        for name, value in attributes.items():
            setattr(self, name, value)


class Agent:
    async def astream(self, state, stream_mode):
        messages = state["messages"]
        yield {"messages": messages + [Message("", [
            {"id": "call-1", "name": "search_movies", "args": {"query": "Jaws"}},
        ])]}
        yield {"messages": messages + [Message("", [
            {"id": "call-1", "name": "search_movies", "args": {"query": "Jaws"}},
        ]), Message("[]", name="search_movies", tool_call_id="call-1", status="success", artifact={
            "structured_content": {"result": [object(), object()]},
        })]}


class AgentTurnTests(SimpleTestCase):
    def test_reports_each_search_request_and_result_once(self):
        output = []

        state = async_to_sync(AgentTurn(Agent(), [], output.append).run)()

        self.assertEqual(len(state["messages"]), 2)
        self.assertEqual(output, [
            "Search requested: {'query': 'Jaws'}",
            "Search completed: 2 results.",
        ])

    def test_outcome_reports_blocked_search(self):
        output = []
        turn = AgentTurn(None, [], output.append)

        turn._report_search_outcome(Message("Tool call limit exceeded", name="search_movies", tool_call_id="call-1", status="error"))

        self.assertEqual(output, ["Search blocked: tool-call limit reached."])
