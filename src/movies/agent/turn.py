from langgraph.types import Command


class AgentTurn:
    """Run one agent turn and report newly observed movie searches."""

    def __init__(self, agent, conversation, output):
        self.agent = agent
        self.conversation = conversation
        self.output = output
        self.seen_search_calls = self._get_search_call_ids(conversation)
        self.seen_search_results = self._get_search_result_ids(conversation)
        self.state = {"messages": conversation}

    @staticmethod
    def _get_search_call_ids(messages):
        return {
            call.get("id")
            for message in messages
            for call in getattr(message, "tool_calls", [])
            if call.get("name") == "search_movies" and call.get("id")
        }

    @staticmethod
    def _get_search_result_ids(messages):
        return {
            message.tool_call_id
            for message in messages
            if getattr(message, "name", None) == "search_movies"
        }

    @property
    def interrupt(self):
        interrupts = self.state.get("__interrupt__", ())
        return interrupts[0].value if interrupts else None

    async def run(self, config=None):
        stream = self.agent.astream(
            {"messages": self.conversation},
            stream_mode="values",
            **({"config": config} if config is not None else {}),
        )
        async for state in stream:
            self.state = state
            self._report(state["messages"])
        return self.state

    async def resume(self, clarification, config):
        async for state in self.agent.astream(
            Command(resume=clarification),
            stream_mode="values",
            config=config,
            reset_searches=False,
        ):
            self.state = state
            self._report(state["messages"])
        return self.state

    def _report(self, messages):
        for message in messages:
            self._report_search_requests(message)
            self._report_search_outcome(message)

    def _report_search_requests(self, message):
        for call in getattr(message, "tool_calls", []):
            call_id = call.get("id")
            if call["name"] == "search_movies" and call_id not in self.seen_search_calls:
                self.output(f"Search requested: {call['args']}")
                self.seen_search_calls.add(call_id)

    def _report_search_outcome(self, message):
        if getattr(message, "name", None) != "search_movies":
            return

        if not self._remember_search_result_id(message):
            return

        if getattr(message, "status", None) == "error":
            if "Tool call limit exceeded" in message.content:
                self.output("Search blocked: tool-call limit reached.")
            else:
                self.output(f"Search failed: {message.content}")
            return

        self.output(f"Search completed: {self._result_count(message)} results.")

    def _remember_search_result_id(self, message):
        result_id = getattr(message, "tool_call_id", None)
        if not result_id or result_id in self.seen_search_results:
            return False
        self.seen_search_results.add(result_id)
        return True

    @staticmethod
    def _result_count(message):
        artifact = getattr(message, "artifact", {}) or {}
        return len(artifact.get("structured_content", {}).get("result", []))
