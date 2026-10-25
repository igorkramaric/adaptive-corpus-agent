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


async def resume(agent, value):
    states = []
    async for state in agent.astream(
        Command(resume=value),
        stream_mode="values",
        config={"configurable": {"thread_id": "test"}},
        reset_searches=False,
    ):
        states.append(state)
    return states


async def escalate(*_):
    return True


async def do_not_escalate(*_):
    return False


class MovieAgentGraphTests(SimpleTestCase):
    def test_no_follow_up_finishes_without_human_review(self):
        model = FinalReplyModel()
        agent = MovieAgent(
            model, [], "Use the corpus.", Reply, max_searches=3,
            should_escalate_follow_up=do_not_escalate,
        )

        states = async_to_sync(collect_states)(agent)

        self.assertEqual(model.response_format, Reply)
        self.assertEqual(states[-1]["structured_response"], {
            "needs_follow_up": False,
            "text": "Grounded answer.",
        })
        self.assertNotIn("__interrupt__", states[-1])

    def test_follow_up_goes_directly_to_clarification_without_escalation(self):
        agent = MovieAgent(
            ClarificationModel(), [], "Use the corpus.", Reply, max_searches=3,
            should_escalate_follow_up=do_not_escalate,
        )

        initial = async_to_sync(collect_states)(agent)
        interrupt = initial[-1]["__interrupt__"][0]
        self.assertEqual(interrupt.value, {
            "kind": "clarification",
            "question": "Which movie are you asking about?",
        })

        resumed = async_to_sync(resume)(agent, "Jaws")
        self.assertFalse(resumed[-1]["structured_response"]["needs_follow_up"])

    def test_escalation_interrupt_includes_the_tentative_follow_up(self):
        agent = MovieAgent(
            ClarificationModel(), [], "Use the corpus.", Reply, max_searches=3,
            should_escalate_follow_up=escalate,
        )

        states = async_to_sync(collect_states)(agent)
        self.assertEqual(states[-1]["__interrupt__"][0].value, {
            "kind": "follow_up_review",
            "question": "Should I use this tentative decision?",
            "tentative_decision": "FOLLOW_UP",
            "proposed_follow_up": "Which movie are you asking about?",
            "choices": ["yes", "no", "skip"],
        })

    def test_yes_keeps_the_tentative_decision(self):
        agent = MovieAgent(
            ClarificationModel(), [], "Use the corpus.", Reply, max_searches=3,
            should_escalate_follow_up=escalate,
        )
        async_to_sync(collect_states)(agent)

        states = async_to_sync(resume)(agent, "yes")
        self.assertEqual(states[-1]["follow_up_feedback"], "yes")
        self.assertTrue(states[-1]["structured_response"]["needs_follow_up"])
        self.assertEqual(states[-1]["__interrupt__"][0].value["kind"], "clarification")

    def test_no_reverses_the_tentative_decision(self):
        agent = MovieAgent(
            ClarificationModel(), [], "Use the corpus.", Reply, max_searches=3,
            should_escalate_follow_up=escalate,
        )
        async_to_sync(collect_states)(agent)

        states = async_to_sync(resume)(agent, "no")
        self.assertEqual(states[-1]["follow_up_feedback"], "no")
        self.assertFalse(states[-1]["structured_response"]["needs_follow_up"])
        self.assertEqual(
            states[-1]["structured_response"]["text"],
            "I can’t answer that from the retrieved evidence.",
        )
        self.assertNotIn("__interrupt__", states[-1])

    def test_skip_uses_the_tentative_decision(self):
        agent = MovieAgent(
            ClarificationModel(), [], "Use the corpus.", Reply, max_searches=3,
            should_escalate_follow_up=escalate,
        )
        async_to_sync(collect_states)(agent)

        states = async_to_sync(resume)(agent, "skip")
        self.assertEqual(states[-1]["follow_up_feedback"], "skip")
        self.assertTrue(states[-1]["structured_response"]["needs_follow_up"])
        self.assertEqual(states[-1]["__interrupt__"][0].value["kind"], "clarification")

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


class BudgetModel:
    def bind_tools(self, tools, response_format):
        return self

    async def ainvoke(self, messages):
        results = [message for message in messages if isinstance(message, ToolMessage)]
        clarifications = [
            message for message in messages
            if getattr(message, "content", None) in {"Jaws", "more detail"}
        ]
        thresholds = (4, 8, 10)
        phase = len(clarifications)
        if len(results) < thresholds[phase]:
            return AIMessage(content="", tool_calls=[{
                "name": "search_movies",
                "args": {"query": f"phase {phase}"},
                "id": f"call-{len(results) + 1}",
            }])
        if phase < 2:
            return AIMessage(content="", additional_kwargs={"parsed": Reply(
                needs_follow_up=True, text="Which movie are you asking about?",
            )})
        return AIMessage(content="", additional_kwargs={"parsed": Reply(
            needs_follow_up=False, text="Final answer.",
        )})


class PhaseLimitModel:
    def bind_tools(self, tools, response_format):
        return self

    async def ainvoke(self, messages):
        results = [message for message in messages if isinstance(message, ToolMessage)]
        if len(results) < 3:
            return AIMessage(content="", tool_calls=[{
                "name": "search_movies",
                "args": {"query": "Jaws"},
                "id": f"call-{len(results) + 1}",
            }])
        return AIMessage(content="", additional_kwargs={"parsed": Reply(
            needs_follow_up=True, text="Which movie are you asking about?",
        )})


class SearchBudgetTests(SimpleTestCase):
    def test_clarification_resets_only_the_phase_budget_and_total_stops_at_seven(self):
        calls = []

        @tool
        async def search_movies(query: str):
            """Search the movie corpus."""
            calls.append(query)
            return "result"

        agent = MovieAgent(
            BudgetModel(), [search_movies], "Use the corpus.", Reply,
            max_searches=3, max_searches_total=7,
            should_escalate_follow_up=do_not_escalate,
        )
        initial = async_to_sync(collect_states)(agent)
        self.assertEqual(agent._searches_this_phase, 3)
        self.assertEqual(agent._searches_total, 3)
        self.assertEqual(initial[-1]["__interrupt__"][0].value["kind"], "clarification")

        first_clarification = async_to_sync(resume)(agent, "Jaws")
        self.assertEqual(agent._searches_this_phase, 3)
        self.assertEqual(agent._searches_total, 6)
        self.assertEqual(first_clarification[-1]["__interrupt__"][0].value["kind"], "clarification")

        final = async_to_sync(resume)(agent, "more detail")
        self.assertEqual(agent._searches_this_phase, 1)
        self.assertEqual(agent._searches_total, 7)
        self.assertFalse(final[-1]["structured_response"]["needs_follow_up"])
        self.assertEqual(len(calls), 7)
        blocked = [
            message for message in final[-1]["messages"]
            if isinstance(message, ToolMessage) and message.status == "error"
        ]
        self.assertEqual(len(blocked), 3)
        self.assertTrue(all(
            message.content == "Tool call limit exceeded. Do not call 'search_movies' again."
            for message in blocked
        ))

    def test_human_review_choices_do_not_reset_the_phase_budget(self):
        for feedback in ("yes", "no", "skip"):
            with self.subTest(feedback=feedback):
                calls = []

                @tool
                async def search_movies(query: str):
                    """Search the movie corpus."""
                    calls.append(query)
                    return "result"

                agent = MovieAgent(
                    PhaseLimitModel(), [search_movies], "Use the corpus.", Reply,
                    max_searches=3, max_searches_total=7,
                    should_escalate_follow_up=escalate,
                )
                async_to_sync(collect_states)(agent)
                self.assertEqual(agent._searches_this_phase, 3)
                self.assertEqual(agent._searches_total, 3)

                async_to_sync(resume)(agent, feedback)
                self.assertEqual(agent._searches_this_phase, 3)
                self.assertEqual(agent._searches_total, 3)
                self.assertEqual(calls, ["Jaws", "Jaws", "Jaws"])


class ExhaustedBudgetModel(BudgetModel):
    async def ainvoke(self, messages):
        results = [message for message in messages if isinstance(message, ToolMessage)]
        clarifications = [
            message for message in messages
            if getattr(message, "content", None) in {"Jaws", "more detail"}
        ]
        thresholds = (4, 8, 10)
        phase = len(clarifications)
        if len(results) < thresholds[phase]:
            return AIMessage(content="", tool_calls=[{
                "name": "search_movies",
                "args": {"query": f"phase {phase}"},
                "id": f"call-{len(results) + 1}",
            }])
        return AIMessage(content="", additional_kwargs={"parsed": Reply(
            needs_follow_up=True, text="Which movie are you asking about?",
        )})


class ExhaustedSearchBudgetTests(SimpleTestCase):
    def test_total_limit_ends_a_follow_up_instead_of_interrupting_again(self):
        calls = []

        @tool
        async def search_movies(query: str):
            """Search the movie corpus."""
            calls.append(query)
            return "result"

        agent = MovieAgent(
            ExhaustedBudgetModel(), [search_movies], "Use the corpus.", Reply,
            max_searches=3, max_searches_total=7,
            should_escalate_follow_up=do_not_escalate,
        )
        async_to_sync(collect_states)(agent)
        async_to_sync(resume)(agent, "Jaws")
        final = async_to_sync(resume)(agent, "more detail")

        self.assertEqual(len(calls), 7)
        self.assertEqual(agent._searches_total, 7)
        self.assertEqual(final[-1]["structured_response"], {
            "needs_follow_up": False,
            "text": "I can’t retrieve more evidence because this run has reached its search limit.",
        })
        self.assertNotIn("__interrupt__", final[-1])


class ProceduralLearningTests(SimpleTestCase):
    def make_agent(self, model=None):
        from unittest.mock import AsyncMock

        self.candidate = {
            "situation": "Retrieved passages only mention an out-of-scope entity incidentally.",
            "procedure": "Finish with a corpus limitation when clarification cannot improve retrieval.",
        }
        self.generate = AsyncMock(return_value=self.candidate)
        self.save = AsyncMock()
        return MovieAgent(
            model or ClarificationModel(), [], "Use the corpus.", Reply,
            max_searches=3, should_escalate_follow_up=escalate,
            generate_procedure=self.generate, save_procedure=self.save,
        )

    def test_yes_generates_one_candidate_and_waits_for_approval(self):
        agent = self.make_agent()
        async_to_sync(collect_states)(agent)

        states = async_to_sync(resume)(agent, "yes")

        self.generate.assert_awaited_once()
        messages, tentative, resolved, feedback = self.generate.await_args.args
        self.assertTrue(messages)
        self.assertTrue(tentative["needs_follow_up"])
        self.assertTrue(resolved["needs_follow_up"])
        self.assertEqual(feedback, "yes")
        payload = states[-1]["__interrupt__"][0].value
        self.assertEqual(payload["kind"], "procedure_approval")
        self.assertEqual(payload["candidate"], self.candidate)
        self.assertEqual(payload["choices"], ["approve", "reject"])
        self.save.assert_not_awaited()

    def test_no_passes_the_corrected_decision_to_generation(self):
        agent = self.make_agent()
        async_to_sync(collect_states)(agent)

        states = async_to_sync(resume)(agent, "no")

        _, tentative, resolved, feedback = self.generate.await_args.args
        self.assertTrue(tentative["needs_follow_up"])
        self.assertFalse(resolved["needs_follow_up"])
        self.assertEqual(feedback, "no")
        self.assertEqual(states[-1]["__interrupt__"][0].value["decision"], "NO_FOLLOW_UP")

    def test_skip_generates_and_saves_nothing(self):
        agent = self.make_agent()
        async_to_sync(collect_states)(agent)

        states = async_to_sync(resume)(agent, "skip")

        self.generate.assert_not_awaited()
        self.save.assert_not_awaited()
        self.assertEqual(states[-1]["__interrupt__"][0].value["kind"], "clarification")

    def test_approved_candidate_is_saved_with_resolved_decision(self):
        agent = self.make_agent()
        async_to_sync(collect_states)(agent)
        async_to_sync(resume)(agent, "no")

        states = async_to_sync(resume)(agent, "approve")

        self.generate.assert_awaited_once()
        self.save.assert_awaited_once_with(self.candidate, "NO_FOLLOW_UP")
        self.assertFalse(states[-1]["structured_response"]["needs_follow_up"])
        self.assertNotIn("__interrupt__", states[-1])

    def test_rejection_saves_nothing_and_continues_to_clarification(self):
        agent = self.make_agent()
        async_to_sync(collect_states)(agent)
        async_to_sync(resume)(agent, "yes")

        states = async_to_sync(resume)(agent, "reject")

        self.save.assert_not_awaited()
        self.assertEqual(states[-1]["__interrupt__"][0].value["kind"], "clarification")

    def test_generation_failure_preserves_resolved_decision(self):
        agent = self.make_agent()
        self.generate.side_effect = RuntimeError("model unavailable")
        async_to_sync(collect_states)(agent)

        with self.assertLogs("movies.agent.graph", level="ERROR"):
            states = async_to_sync(resume)(agent, "no")

        self.assertFalse(states[-1]["structured_response"]["needs_follow_up"])
        self.save.assert_not_awaited()

    def test_save_failure_preserves_resolved_decision(self):
        agent = self.make_agent()
        self.save.side_effect = RuntimeError("store unavailable")
        async_to_sync(collect_states)(agent)
        async_to_sync(resume)(agent, "yes")

        with self.assertLogs("movies.agent.graph", level="ERROR"):
            states = async_to_sync(resume)(agent, "approve")

        self.assertEqual(states[-1]["__interrupt__"][0].value["kind"], "clarification")
