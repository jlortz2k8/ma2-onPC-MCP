# Copyright (c) 2025-2026 thisis-romar. All rights reserved.
# Licensed under the Business Source License 1.1. See LICENSE file.

"""
Telnet Client Module Tests

Tests for GMA2TelnetClient connection, login, command sending, and other functionality.
Uses mocks to simulate Telnet connections and avoid actual network calls.

Uses pytest-asyncio for async testing.
"""


import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ── Circuit Breaker Tests ────────────────────────────────────────────────


class TestCircuitBreaker:
    """Tests for the telnet circuit breaker."""

    def test_initial_state_is_closed(self):
        from src.telnet_client import CircuitBreaker, CircuitState

        cb = CircuitBreaker()
        assert cb.state == CircuitState.CLOSED

    def test_stays_closed_on_success(self):
        from src.telnet_client import CircuitBreaker, CircuitState

        cb = CircuitBreaker(failure_threshold=3)
        cb.record_success()
        assert cb.state == CircuitState.CLOSED

    def test_opens_after_threshold_failures(self):
        from src.telnet_client import CircuitBreaker, CircuitState

        cb = CircuitBreaker(failure_threshold=3)
        cb.record_failure()
        cb.record_failure()
        assert cb.state == CircuitState.CLOSED
        cb.record_failure()
        assert cb.state == CircuitState.OPEN

    def test_open_rejects_requests(self):
        from src.telnet_client import CircuitBreaker

        cb = CircuitBreaker(failure_threshold=2)
        cb.record_failure()
        cb.record_failure()
        assert cb.allow_request() is False

    def test_open_transitions_to_half_open_after_timeout(self):
        from src.telnet_client import CircuitBreaker, CircuitState

        cb = CircuitBreaker(failure_threshold=1, recovery_timeout_s=0.01)
        cb.record_failure()
        assert cb.state == CircuitState.OPEN
        time.sleep(0.02)
        assert cb.state == CircuitState.HALF_OPEN
        assert cb.allow_request() is True

    def test_half_open_closes_on_success(self):
        from src.telnet_client import CircuitBreaker, CircuitState

        cb = CircuitBreaker(failure_threshold=1, recovery_timeout_s=0.01)
        cb.record_failure()
        time.sleep(0.02)
        assert cb.state == CircuitState.HALF_OPEN
        cb.record_success()
        assert cb.state == CircuitState.CLOSED

    def test_half_open_reopens_on_failure(self):
        from src.telnet_client import CircuitBreaker, CircuitState

        cb = CircuitBreaker(failure_threshold=1, recovery_timeout_s=0.01)
        cb.record_failure()
        time.sleep(0.02)
        assert cb.state == CircuitState.HALF_OPEN
        cb.record_failure()
        assert cb.state == CircuitState.OPEN

    def test_success_resets_failure_count(self):
        from src.telnet_client import CircuitBreaker, CircuitState

        cb = CircuitBreaker(failure_threshold=3)
        cb.record_failure()
        cb.record_failure()
        cb.record_success()  # resets counter
        cb.record_failure()
        cb.record_failure()
        assert cb.state == CircuitState.CLOSED  # not yet at 3

    def test_reset_returns_to_closed(self):
        from src.telnet_client import CircuitBreaker, CircuitState

        cb = CircuitBreaker(failure_threshold=1)
        cb.record_failure()
        assert cb.state == CircuitState.OPEN
        cb.reset()
        assert cb.state == CircuitState.CLOSED
        assert cb.allow_request() is True


class TestCircuitBreakerIntegration:
    """Tests for circuit breaker wired into GMA2TelnetClient."""

    @pytest.mark.asyncio
    @patch("src.telnet_client.telnetlib3.open_connection")
    async def test_send_command_raises_circuit_open_error(self, mock_open_connection):
        from src.telnet_client import CircuitOpenError, GMA2TelnetClient

        mock_reader = MagicMock()
        mock_writer = MagicMock()
        mock_open_connection.return_value = (mock_reader, mock_writer)

        client = GMA2TelnetClient(host="127.0.0.1")
        await client.connect()
        # Force breaker open
        client._breaker._state = "open"
        client._breaker._last_failure_time = time.monotonic()

        with pytest.raises(CircuitOpenError):
            await client.send_command("list")

    @pytest.mark.asyncio
    @patch("src.telnet_client.telnetlib3.open_connection")
    async def test_send_with_response_raises_circuit_open_error(self, mock_open_connection):
        from src.telnet_client import CircuitOpenError, GMA2TelnetClient

        mock_reader = MagicMock()
        mock_writer = MagicMock()
        mock_reader.read = AsyncMock(return_value="OK")
        mock_open_connection.return_value = (mock_reader, mock_writer)

        client = GMA2TelnetClient(host="127.0.0.1")
        await client.connect()
        client._breaker._state = "open"
        client._breaker._last_failure_time = time.monotonic()

        with pytest.raises(CircuitOpenError):
            await client.send_command_with_response("list")


# ── Original Tests ───────────────────────────────────────────────────────


class TestGMA2TelnetClientInit:
    """Tests for GMA2TelnetClient initialization."""

    def test_client_init_with_default_values(self):
        """Test initializing client with default values."""
        from src.telnet_client import GMA2TelnetClient

        client = GMA2TelnetClient(host="192.168.1.100")

        assert client.host == "192.168.1.100"
        assert client.port == 30000  # default port
        assert client.user == "administrator"  # default user
        assert client.password == "admin"  # default password
        assert client._connection is None

    def test_client_init_with_custom_values(self):
        """Test initializing client with custom values."""
        from src.telnet_client import GMA2TelnetClient

        client = GMA2TelnetClient(
            host="10.0.0.1", port=30001, user="custom_user", password="custom_pass"
        )

        assert client.host == "10.0.0.1"
        assert client.port == 30001
        assert client.user == "custom_user"
        assert client.password == "custom_pass"


class TestGMA2TelnetClientConnection:
    """Tests for GMA2TelnetClient connection functionality (async)."""

    @pytest.mark.asyncio
    @patch("src.telnet_client.telnetlib3.open_connection")
    async def test_connect_success(self, mock_open_connection):
        """Test successful connection establishment."""
        from src.telnet_client import GMA2TelnetClient

        # Configure mock behavior - simulate telnetlib3 reader/writer
        mock_reader = MagicMock()
        mock_writer = MagicMock()
        mock_open_connection.return_value = (mock_reader, mock_writer)

        client = GMA2TelnetClient(host="192.168.1.100")
        await client.connect()

        # Verify open_connection was called correctly
        mock_open_connection.assert_called_once_with(
            host="192.168.1.100",
            port=30000,
        )
        assert client._connection is not None
        assert client._reader is mock_reader
        assert client._writer is mock_writer

    @pytest.mark.asyncio
    @patch("src.telnet_client.telnetlib3.open_connection")
    async def test_login_success(self, mock_open_connection):
        """Test successful login."""
        from src.telnet_client import GMA2TelnetClient

        # Configure mock behavior
        mock_reader = MagicMock()
        mock_writer = MagicMock()
        # Simulate async read
        mock_reader.read = AsyncMock(return_value="Login successful")
        mock_open_connection.return_value = (mock_reader, mock_writer)

        client = GMA2TelnetClient(host="192.168.1.100")
        await client.connect()
        result = await client.login()

        # Verify login command was sent
        expected_cmd = 'login "administrator" "admin"\r\n'
        mock_writer.write.assert_called_with(expected_cmd)
        assert result is True

    @pytest.mark.asyncio
    @patch("src.telnet_client.telnetlib3.open_connection")
    async def test_send_command(self, mock_open_connection):
        """Test sending a command."""
        from src.telnet_client import GMA2TelnetClient

        # Configure mock behavior
        mock_reader = MagicMock()
        mock_writer = MagicMock()
        mock_reader.read = AsyncMock(return_value="OK")
        mock_open_connection.return_value = (mock_reader, mock_writer)

        client = GMA2TelnetClient(host="192.168.1.100")
        await client.connect()
        await client.send_command("selfix fixture 1 thru 10")

        # Verify command was sent correctly
        expected_cmd = "selfix fixture 1 thru 10\r\n"
        mock_writer.write.assert_called_with(expected_cmd)

    @pytest.mark.asyncio
    @patch("src.telnet_client.telnetlib3.open_connection")
    async def test_disconnect(self, mock_open_connection):
        """Test closing connection."""
        from src.telnet_client import GMA2TelnetClient

        mock_reader = MagicMock()
        mock_writer = MagicMock()
        mock_open_connection.return_value = (mock_reader, mock_writer)

        client = GMA2TelnetClient(host="192.168.1.100")
        await client.connect()
        await client.disconnect()

        # Verify connection was closed
        mock_writer.close.assert_called_once()
        assert client._connection is None


class TestGMA2TelnetClientContextManager:
    """Tests for GMA2TelnetClient as an async context manager."""

    @pytest.mark.asyncio
    @patch("src.telnet_client.telnetlib3.open_connection")
    async def test_async_context_manager(self, mock_open_connection):
        """Test managing connection with async with statement."""
        from src.telnet_client import GMA2TelnetClient

        mock_reader = MagicMock()
        mock_writer = MagicMock()
        mock_reader.read = AsyncMock(return_value="OK")
        mock_open_connection.return_value = (mock_reader, mock_writer)

        async with GMA2TelnetClient(host="192.168.1.100") as client:
            await client.send_command("test command")

        # Verify connection was closed when exiting context
        mock_writer.close.assert_called_once()


class TestIdleLink:
    """A busy console must never be blocked by a link that nobody is reading."""

    LINE = b'Macro : Attribute "COLORRGB1" At 100\r\n'

    async def _run(self, serve, use):
        """Run *use(client)* against a real local socket served by *serve*."""
        import asyncio

        from src.telnet_client import GMA2TelnetClient

        async def handler(reader, writer):
            try:
                await serve(reader, writer)
            finally:
                writer.close()

        server = await asyncio.start_server(handler, "127.0.0.1", 0)
        client = GMA2TelnetClient("127.0.0.1", server.sockets[0].getsockname()[1])
        try:
            await client.connect()
            return await use(client)
        finally:
            await client.disconnect()
            server.close()

    async def test_idle_link_does_not_block_the_console(self):
        import asyncio

        done = asyncio.Event()

        async def serve(reader, writer):
            for _ in range(300):  # about 4 MB
                writer.write(self.LINE * 350)
                await writer.drain()
            done.set()
            await asyncio.sleep(1)

        async def use(client):
            await asyncio.wait_for(done.wait(), timeout=20)

        await self._run(serve, use)

    async def test_old_text_does_not_leak_into_the_next_reply(self):
        import asyncio

        async def serve(reader, writer):
            writer.write(b"OLD TEXT\r\n" * 3000)  # 30 KB: below the discard size
            while b"list" not in await reader.read(1024):
                pass
            writer.write(b"REPLY\r\n")
            await asyncio.sleep(3)

        async def use(client):
            return await client.send_command_with_response("list world")

        reply = await self._run(serve, use)
        assert "REPLY" in reply
        assert "OLD TEXT" not in reply

    async def test_long_reply_is_not_cut(self):
        import asyncio

        async def serve(reader, writer):
            while b"list" not in await reader.read(1024):
                pass
            writer.write(b"".join(b"row %06d\r\n" % i for i in range(30000)))  # 360 KB
            await asyncio.sleep(15)

        async def use(client):
            return await client.send_command_with_response("list all", delay=0.5)

        reply = await self._run(serve, use)
        assert reply.count("row ") == 30000

    async def test_disconnect_stops_the_idle_reader(self):
        import asyncio

        async def serve(reader, writer):
            await asyncio.sleep(1)

        async def use(client):
            task = client._idle_reader_task
            await client.disconnect()
            await asyncio.sleep(0)
            return task

        task = await self._run(serve, use)
        assert task.done()
