from decimal import Decimal

from django.db import migrations


def seed_gpt_5_4_mini_pricing(apps, schema_editor):
    LLMPricing = apps.get_model("llm_costs", "LLMPricing")
    LLMPricing.objects.get_or_create(
        model_name="gpt-5.4-mini",
        defaults={
            "cost_per_1m_input": Decimal("0.750000"),
            "cost_per_1m_output": Decimal("4.500000"),
        },
    )


def leave_existing_pricing(apps, schema_editor):
    # A model price may have existed before this migration was applied.
    # Do not delete it when reversing the schema migration.
    pass


class Migration(migrations.Migration):
    dependencies = [("llm_costs", "0001_initial")]

    operations = [migrations.RunPython(seed_gpt_5_4_mini_pricing, leave_existing_pricing)]
