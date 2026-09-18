from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

from django.test import TestCase

from llm_costs.models import LLMPricing, LLMUsage
from llm_costs.usage import LLMUsageCallback


class LLMUsageCallbackTests(TestCase):
    def setUp(self):
        self.pricing, _ = LLMPricing.objects.update_or_create(
            model_name="gpt-5.4-mini",
            defaults={
                "cost_per_1m_input": Decimal("0.500000"),
                "cost_per_1m_output": Decimal("2.000000"),
            },
        )

    def test_records_one_usage_row_for_a_model_call(self):
        session_id = uuid4()
        callback = LLMUsageCallback(session_id, "gpt-5.4-mini")
        response = SimpleNamespace(llm_output={
            "token_usage": {"prompt_tokens": 2000, "completion_tokens": 500},
        })

        callback.on_llm_end(response)

        usage = LLMUsage.objects.get()
        self.assertEqual(usage.pricing, self.pricing)
        self.assertEqual(usage.session_id, session_id)
        self.assertEqual(usage.tokens_input, 2000)
        self.assertEqual(usage.tokens_output, 500)
        self.assertEqual(usage.cost, Decimal("0.00200000"))

    def test_accepts_responses_api_token_field_names(self):
        callback = LLMUsageCallback(uuid4(), "gpt-5.4-mini")
        response = SimpleNamespace(llm_output={
            "token_usage": {"input_tokens": 10, "output_tokens": 5},
        })

        callback.on_llm_end(response)

        usage = LLMUsage.objects.get()
        self.assertEqual((usage.tokens_input, usage.tokens_output), (10, 5))
