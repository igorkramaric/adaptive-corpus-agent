from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from asgiref.sync import async_to_sync
from django.test import SimpleTestCase
from langchain_core.messages import AIMessage

from movies.agent.graph import MovieAgent as GraphMovieAgent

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

    async def astream(self, state, stream_mode, config, reset_searches=True):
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


class MemoryDecider:
    def __init__(self, decision):
        self.decision = decision
        self.messages = None

    async def ainvoke(self, messages):
        self.messages = messages
        return self.decision


class ClarificationModel:
    def bind_tools(self, tools, response_format):
        return self

    async def ainvoke(self, messages):
        has_clarification = any(
            getattr(message, "content", None) == "Jaws" for message in messages
        )
        reply = loop.AgentReply(
            needs_follow_up=not has_clarification,
            text="Which movie are you asking about?" if not has_clarification else "Jaws answer.",
        )
        return AIMessage(content="", additional_kwargs={"parsed": reply})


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
            patch(
                "movies.agent.loop.AgentLoop._apply_procedural_memory",
                new_callable=AsyncMock,
                side_effect=lambda reply, messages: reply,
            ),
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
            patch(
                "movies.agent.loop.AgentLoop._apply_procedural_memory",
                new_callable=AsyncMock,
                side_effect=lambda reply, messages: reply,
            ),
            patch("movies.agent.loop.AgentLoop._terminal_input", new_callable=AsyncMock, return_value="Jaws"),
        ):
            answer = async_to_sync(loop.AgentLoop("What went wrong during production?", output.append).run)()

        self.assertEqual(answer, "Agent final answer.")
        self.assertEqual(movie_agent.call_args.kwargs["response_schema"], loop.AgentReply)
        self.assertEqual(movie_agent.call_args.kwargs["max_searches"], loop.MAX_SEARCHES_PER_PHASE)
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

    def test_applicable_memory_overrides_the_agent_follow_up_decision(self):
        agent_loop = loop.AgentLoop("Question")
        agent_loop._memory_decider = MemoryDecider(loop.MemoryApplicability(
            applies=True,
            memory_id="memory-123",
            reason="The corpus does not establish that Nolan directed a corpus movie.",
        ))
        memory = SimpleNamespace(key="memory-123", value={
            "situation": "An out-of-scope entity is mentioned incidentally.",
            "procedure": "Do not follow up when another search would not help.",
            "metadata": {"decision": "NO_FOLLOW_UP"},
        })
        reply = loop.AgentReply(needs_follow_up=True, text="Which film do you mean?")

        with patch("movies.agent.loop.retrieve_procedures", return_value=[memory]):
            result = async_to_sync(agent_loop._apply_procedural_memory)(reply, [
                {"role": "user", "content": "Which movie was directed by Nolan?"},
            ])

        self.assertFalse(result.needs_follow_up)
        self.assertEqual(result.text, "The corpus does not establish that Nolan directed a corpus movie.")
        self.assertIn("Memory ID: memory-123", agent_loop._memory_decider.messages[1].content)
        self.assertIn("Approved decision: NO_FOLLOW_UP", agent_loop._memory_decider.messages[1].content)

    def test_non_applicable_memory_leaves_the_agent_reply_unchanged(self):
        agent_loop = loop.AgentLoop("Question")
        agent_loop._memory_decider = MemoryDecider(loop.MemoryApplicability(
            applies=False,
            memory_id=None,
            reason="The memory does not apply.",
        ))
        memory = SimpleNamespace(key="memory-123", value={
            "situation": "A different situation.",
            "procedure": "A different procedure.",
            "metadata": {"decision": "NO_FOLLOW_UP"},
        })
        reply = loop.AgentReply(needs_follow_up=True, text="Which film do you mean?")

        with patch("movies.agent.loop.retrieve_procedures", return_value=[memory]):
            result = async_to_sync(agent_loop._apply_procedural_memory)(reply, [])

        self.assertIs(result, reply)

    def test_empty_memory_does_not_invoke_the_applicability_decision(self):
        agent_loop = loop.AgentLoop("Question")
        agent_loop._memory_decider = MemoryDecider(loop.MemoryApplicability(
            applies=False,
            memory_id=None,
            reason="Unused.",
        ))
        reply = loop.AgentReply(needs_follow_up=True, text="Which film do you mean?")

        with patch("movies.agent.loop.retrieve_procedures", return_value=[]):
            result = async_to_sync(agent_loop._apply_procedural_memory)(reply, [])

        self.assertIs(result, reply)
        self.assertIsNone(agent_loop._memory_decider.messages)

    def test_escalation_check_uses_retrieval_evidence(self):
        agent_loop = loop.AgentLoop("Question")
        agent_loop._escalation_decider = MemoryDecider(
            loop.FollowUpEscalation(escalate=True)
        )
        reply = loop.AgentReply(needs_follow_up=True, text="Which movie do you mean?")
        search_result = Message("[]", name="search_movies")

        result = async_to_sync(agent_loop._should_escalate_follow_up)(reply, [search_result])

        self.assertTrue(result)
        self.assertIn("empty, weak, tangential, or contradictory", agent_loop._escalation_decider.messages[0].content)

    def test_escalation_check_skips_runs_without_retrieval(self):
        agent_loop = loop.AgentLoop("Question")
        agent_loop._escalation_decider = MemoryDecider(
            loop.FollowUpEscalation(escalate=True)
        )
        reply = loop.AgentReply(needs_follow_up=True, text="Which movie do you mean?")

        result = async_to_sync(agent_loop._should_escalate_follow_up)(reply, [])

        self.assertFalse(result)
        self.assertIsNone(agent_loop._escalation_decider.messages)

    def test_cli_resumes_the_interrupted_graph_with_the_clarification(self):
        output = []
        agent_loop = loop.AgentLoop("What went wrong during production?", output.append)
        agent = GraphMovieAgent(
            ClarificationModel(),
            [],
            "Use the corpus.",
            loop.AgentReply,
            max_searches=3,
        )

        with patch.object(agent_loop, "_terminal_input", new_callable=AsyncMock, return_value="Jaws"):
            answer = async_to_sync(agent_loop._run_conversation)(agent, stop_after_follow_up=False)

        self.assertEqual(answer, "Jaws answer.")
        self.assertEqual(output, [
            "Agent: Which movie are you asking about?",
            "Agent: Jaws answer.",
        ])

    def test_cli_normalizes_all_feedback_choices(self):
        for entered, expected in (("y", "yes"), ("N", "no"), ("skip", "skip"), ("S", "skip")):
            with self.subTest(entered=entered):
                agent_loop = loop.AgentLoop("Question")
                with patch.object(
                    agent_loop, "_terminal_input", new_callable=AsyncMock, return_value=entered,
                ):
                    result = async_to_sync(agent_loop._read_follow_up_feedback)()

                self.assertEqual(result, expected)

    def test_cli_reprompts_for_invalid_feedback(self):
        output = []
        agent_loop = loop.AgentLoop("Question", output.append)
        with patch.object(
            agent_loop,
            "_terminal_input",
            new_callable=AsyncMock,
            side_effect=["maybe", "yes"],
        ):
            result = async_to_sync(agent_loop._read_follow_up_feedback)()

        self.assertEqual(result, "yes")
        self.assertEqual(output, ["Please enter yes, no, or skip."])

    def test_one_turn_returns_an_interrupted_follow_up_without_reading_input(self):
        output = []
        agent_loop = loop.AgentLoop("What went wrong during production?", output.append)
        agent = GraphMovieAgent(
            ClarificationModel(),
            [],
            "Use the corpus.",
            loop.AgentReply,
            max_searches=3,
        )

        with patch.object(agent_loop, "_terminal_input", new_callable=AsyncMock) as input_:
            reply = async_to_sync(agent_loop._run_conversation)(agent, stop_after_follow_up=True)

        self.assertTrue(reply.needs_follow_up)
        self.assertEqual(reply.text, "Which movie are you asking about?")
        self.assertEqual(output, ["Agent: Which movie are you asking about?"])
        input_.assert_not_awaited()


class ProceduralLearningCLITests(SimpleTestCase):
    def test_cli_displays_rule_and_reprompts_before_approval(self):
        output = []
        agent_loop = loop.AgentLoop("What happened during production?", output.append)
        candidate = {
            "situation": "Evidence cannot establish the requested fact.",
            "procedure": "Report the limitation when clarification would not help.",
        }
        generate = AsyncMock(return_value=candidate)
        save = AsyncMock()
        escalate = AsyncMock(return_value=True)
        agent = GraphMovieAgent(
            ClarificationModel(), [], "Use the corpus.", loop.AgentReply, max_searches=3,
            should_escalate_follow_up=escalate,
            generate_procedure=generate, save_procedure=save,
        )
        with patch.object(
            agent_loop, "_terminal_input", new_callable=AsyncMock,
            side_effect=["no", "maybe", "approve"],
        ):
            answer = async_to_sync(agent_loop._run_conversation)(agent, stop_after_follow_up=False)

        save.assert_awaited_once_with(candidate, "NO_FOLLOW_UP")
        self.assertIn(f"Agent: Candidate rule: {candidate['procedure']}", output)
        self.assertIn("Please enter approve or reject.", output)
        self.assertEqual(answer, "I can’t answer that from the retrieved evidence.")

    def test_storage_uses_the_existing_memory_structure(self):
        agent_loop = loop.AgentLoop("Question")
        candidate = {"situation": "A general situation.", "procedure": "A reusable rule."}
        with patch("movies.agent.loop.store_procedure", return_value="memory-id") as save:
            async_to_sync(agent_loop._save_procedure)(candidate, "NO_FOLLOW_UP")
        save.assert_called_once_with(
            candidate["situation"], candidate["procedure"], metadata={"decision": "NO_FOLLOW_UP"},
        )

    def test_rule_generator_receives_tentative_and_corrected_decisions(self):
        agent_loop = loop.AgentLoop("Question")
        candidate = loop.ProceduralRuleCandidate(situation="General context.", procedure="A rule.")
        agent_loop._rule_generator = AsyncMock()
        agent_loop._rule_generator.ainvoke.return_value = candidate
        result = async_to_sync(agent_loop._generate_procedure)(
            [{"role": "user", "content": "Question"}],
            {"needs_follow_up": True, "text": "Which film?"},
            {"needs_follow_up": False, "text": "Corpus limitation."},
            "no",
        )
        self.assertEqual(result, candidate.model_dump())
        context = agent_loop._rule_generator.ainvoke.await_args.args[0][1].content
        self.assertIn("Current needs_follow_up: True", context)
        self.assertIn("Human feedback: no", context)
        self.assertIn("Resolved needs_follow_up: False", context)

    def test_eval_stops_at_review_without_generating_or_saving(self):
        agent_loop = loop.AgentLoop("Question", lambda _: None)
        generate = AsyncMock()
        save = AsyncMock()
        agent = GraphMovieAgent(
            ClarificationModel(), [], "Use the corpus.", loop.AgentReply, max_searches=3,
            should_escalate_follow_up=AsyncMock(return_value=True),
            generate_procedure=generate, save_procedure=save,
        )
        with patch.object(agent_loop, "_terminal_input", new_callable=AsyncMock) as input_:
            reply = async_to_sync(agent_loop._run_conversation)(agent, stop_after_follow_up=True)
        self.assertTrue(reply.needs_follow_up)
        input_.assert_not_awaited()
        generate.assert_not_awaited()
        save.assert_not_awaited()
