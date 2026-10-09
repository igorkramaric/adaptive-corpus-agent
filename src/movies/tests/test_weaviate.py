from contextlib import nullcontext
from io import StringIO
from unittest.mock import Mock, patch

from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import SimpleTestCase

from movies.weaviate import weaviate_client


class WeaviateClientTests(SimpleTestCase):
    @patch("movies.weaviate.weaviate.connect_to_local")
    def test_client_is_closed(self, connect):
        client = Mock()
        connect.return_value = client

        with weaviate_client() as connected_client:
            self.assertIs(connected_client, client)

        client.close.assert_called_once_with()


class CheckWeaviateCommandTests(SimpleTestCase):
    @patch("movies.management.commands.check_weaviate.weaviate_client")
    def test_prints_success_when_weaviate_is_ready(self, client_context):
        client = Mock()
        client.is_ready.return_value = True
        client_context.return_value = nullcontext(client)
        output = StringIO()

        call_command("check_weaviate", stdout=output)

        self.assertEqual(output.getvalue(), "Weaviate OK\n")

    @patch("movies.management.commands.check_weaviate.weaviate_client")
    def test_reports_connection_errors(self, client_context):
        client_context.side_effect = RuntimeError("connection refused")

        with self.assertRaisesMessage(CommandError, "Could not connect to Weaviate: connection refused"):
            call_command("check_weaviate")
