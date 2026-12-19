"""Shared test fixtures."""

from __future__ import annotations

import pytest


class MockResource:
    """Stand-in for a VISA resource.

    Records every command sent to it. Queries return scripted replies: either a fixed
    reply per command, or a queue of replies consumed in order.
    """

    def __init__(self) -> None:
        self.sent: list[str] = []
        self.replies: dict[str, list[str] | str] = {}
        self.closed = False

    def write(self, command: str) -> None:
        self.sent.append(command)

    def query(self, command: str) -> str:
        self.sent.append(command)
        reply = self.replies[command]
        if isinstance(reply, list):
            return reply.pop(0)
        return reply

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def mock_resource() -> MockResource:
    """A fresh MockResource for each test."""
    return MockResource()
