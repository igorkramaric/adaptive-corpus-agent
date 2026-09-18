from django.contrib import admin

from llm_costs.models import LLMPricing, LLMUsage


@admin.register(LLMPricing)
class LLMPricingAdmin(admin.ModelAdmin):
    list_display = ("model_name", "cost_per_1m_input", "cost_per_1m_output")


@admin.register(LLMUsage)
class LLMUsageAdmin(admin.ModelAdmin):
    list_display = ("pricing", "session_id", "tokens_input", "tokens_output", "cost", "created_at")
    list_filter = ("pricing",)
    readonly_fields = ("created_at",)
