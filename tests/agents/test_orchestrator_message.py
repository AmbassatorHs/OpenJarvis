"""A clear "message Chris" must lead to a tool call, not to a question."""

from __future__ import annotations

from openjarvis.agents.orchestrator import OrchestratorAgent
from openjarvis.core.types import ToolResult
from openjarvis.tools._stubs import BaseTool, ToolSpec
from openjarvis.tools.message_request import current_user_request


class _Tool(BaseTool):
    def __init__(self, name):
        self.tool_id = name

    @property
    def spec(self):
        return ToolSpec(name=self.tool_id, description="")

    def execute(self, **params):
        return ToolResult(tool_name=self.tool_id, content="ok", success=True)


class _Engine:
    engine_id = "fake"

    def __init__(self, *replies):
        self.replies, self.offers = list(replies), []

    def generate(self, messages, **kwargs):
        names = [t["function"]["name"] for t in kwargs.get("tools", [])]
        self.offers.append((kwargs.get("tool_choice"), names))
        reply = self.replies.pop(0)
        if isinstance(reply, str):
            return {"content": reply, "finish_reason": "stop"}
        return {
            "content": "",
            "tool_calls": [
                {"id": str(i), "name": name, "arguments": "{}"}
                for i, name in enumerate(reply)
            ],
        }


def _run(request, *replies, tools=("message_person", "contacts_find_phone")):
    engine = _Engine(*replies)
    agent = OrchestratorAgent(engine, "m", tools=[_Tool(n) for n in tools])
    return agent.run(request), engine.offers


ALL = ["message_person", "contacts_find_phone"]


def test_first_step_can_only_message_then_everything_is_back():
    result, offers = _run(
        "send a message to Chris K", ["message_person"], ["message_person"], "Sent."
    )
    assert result.content == "Sent."
    assert offers == [("required", ["message_person"]), (None, ALL), (None, ALL)]


def test_a_false_start_is_silent_and_tried_again():
    from openjarvis.engine.streaming import ReplyStream, stream_reply_to

    spoken = []

    class Talker(_Engine):
        def generate(self, messages, **kwargs):
            from openjarvis.engine.streaming import current_reply

            reply = super().generate(messages, **kwargs)
            if current_reply() is not None:
                spoken.append(reply["content"])
            return reply

    engine = Talker("What should I say?", ["message_person"], "Sent.")
    agent = OrchestratorAgent(engine, "m", tools=[_Tool(n) for n in ALL])
    with stream_reply_to(ReplyStream(lambda text: None)):
        assert agent.run("text Chris K hello").content == "Sent."
    assert spoken == ["Sent."]


def test_after_two_failures_the_normal_step_takes_over():
    class Broken(_Engine):
        def generate(self, messages, **kwargs):
            reply = super().generate(messages, **kwargs)
            if reply["content"] == "boom":
                raise RuntimeError("Failed to parse tool call arguments")
            return reply

    engine = Broken("boom", "boom", "Which Chris?")
    agent = OrchestratorAgent(engine, "m", tools=[_Tool(n) for n in ALL])
    assert agent.run("text Chris hello").content == "Which Chris?"
    assert engine.offers[-1] == (None, ALL)


def test_other_requests_are_untouched():
    _, offers = _run("tell me a joke", "Knock knock.")
    assert offers == [(None, ALL)]


def test_without_the_message_tool_nothing_changes():
    _, offers = _run(
        "text Chris K hello", "What should I say?", tools=("contacts_find_phone",)
    )
    assert offers == [(None, ["contacts_find_phone"])]


def test_tools_see_the_users_words_even_in_parallel_calls():
    seen = []

    class _Spy(_Tool):
        def execute(self, **params):
            return ToolResult(tool_name=self.tool_id, content="ok", success=True)

        def needs_confirmation(self, params):
            seen.append(current_user_request())
            return False

        @property
        def spec(self):
            return ToolSpec(
                name=self.tool_id, description="", requires_confirmation=True
            )

    engine = _Engine(["a", "b"], ["a"], "Done.")
    agent = OrchestratorAgent(engine, "m", tools=[_Spy("a"), _Spy("b")])
    agent.run("[Live voice call. Be short.] text Anna hi")
    assert seen == ["text Anna hi"] * 3
    assert current_user_request() == ""


def test_an_answer_to_a_question_brings_the_request_with_it():
    from openjarvis.agents._stubs import AgentContext
    from openjarvis.core.types import Message, Role
    from openjarvis.tools.message_request import current_opening_request

    seen = []

    class _Spy(_Tool):
        @property
        def spec(self):
            return ToolSpec(
                name=self.tool_id, description="", requires_confirmation=True
            )

        def needs_confirmation(self, params):
            seen.append((current_user_request(), current_opening_request()))
            return False

    context = AgentContext()
    ask = "text Billy that I want his homework"
    context.conversation.add(Message(role=Role.USER, content=ask))
    context.conversation.add(Message(role=Role.ASSISTANT, content="Which Billy?"))
    engine = _Engine(["message_person"], "Sent.")
    agent = OrchestratorAgent(engine, "m", tools=[_Spy("message_person")])
    agent.run("the first one", context=context)
    assert seen == [("the first one", ask)]
    # Picking one of Jarvis's options leads straight to the tool as well.
    assert engine.offers[0] == ("required", ["message_person"])

    engine = _Engine("All right, I won't.")
    agent = OrchestratorAgent(engine, "m", tools=[_Spy("message_person")])
    agent.run("never mind", context=context)
    assert engine.offers == [(None, ["message_person"])]
