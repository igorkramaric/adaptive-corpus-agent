from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = "Run the movies MCP server over stdio for a local MCP client."
    requires_system_checks = []

    def handle(self, *args, **options):
        from movies.mcp.server import mcp

        # stdout belongs to the MCP transport, so do not print a startup banner.
        mcp.run(transport="stdio")
