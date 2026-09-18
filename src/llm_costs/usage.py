from langchain_core.callbacks import BaseCallbackHandler

from llm_costs.models import LLMPricing, LLMUsage


class LLMUsageCallback(BaseCallbackHandler):
    """Persist usage for each completed OpenAI model invocation."""

    def __init__(self, session_id, model_name):
        self.session_id = session_id
        self.model_name = model_name

    def on_llm_end(self, response, **kwargs):
        token_usage = (response.llm_output or {}).get("token_usage") or {}
        tokens_input = token_usage.get("prompt_tokens", token_usage.get("input_tokens"))
        tokens_output = token_usage.get("completion_tokens", token_usage.get("output_tokens"))

        if tokens_input is None or tokens_output is None:
            return

        pricing = LLMPricing.objects.get(model_name=self.model_name)
        LLMUsage.objects.create(
            pricing=pricing,
            session_id=self.session_id,
            tokens_input=tokens_input,
            tokens_output=tokens_output,
            cost=LLMUsage.cost_for_tokens(pricing, tokens_input, tokens_output),
        )
