from decimal import Decimal
from uuid import uuid4

from django.db import models


class LLMPricing(models.Model):
    model_name = models.CharField(max_length=100, unique=True)
    cost_per_1m_input = models.DecimalField(max_digits=12, decimal_places=6)
    cost_per_1m_output = models.DecimalField(max_digits=12, decimal_places=6)

    def __str__(self):
        return self.model_name


class LLMUsage(models.Model):
    pricing = models.ForeignKey(
        LLMPricing,
        on_delete=models.PROTECT,
        related_name="usages",
    )
    session_id = models.UUIDField(default=uuid4, db_index=True)
    tokens_input = models.PositiveIntegerField()
    tokens_output = models.PositiveIntegerField()
    cost = models.DecimalField(max_digits=12, decimal_places=8)
    created_at = models.DateTimeField(auto_now_add=True)

    @classmethod
    def cost_for_tokens(cls, pricing, tokens_input, tokens_output):
        return (
            Decimal(tokens_input) * pricing.cost_per_1m_input
            + Decimal(tokens_output) * pricing.cost_per_1m_output
        ) / Decimal("1000000")

    def __str__(self):
        return f"{self.pricing.model_name}: ${self.cost}"
