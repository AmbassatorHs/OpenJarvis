"""Spoken approvals: unclear answers are asked again, changes rewrite the text."""

from __future__ import annotations

import pytest

from openjarvis.core.types import ToolCall, ToolResult
from openjarvis.tools._stubs import BaseTool, ToolExecutor, ToolSpec
from openjarvis.tools.user_approval import (
    ASK_AGAIN,
    CHANGE_HINT,
    ApprovalRequest,
    UserConfirmation,
    UserReply,
)


@pytest.fixture(autouse=True)
def _one_reply_class(monkeypatch):
    # test_tool_registration reloads the tool modules, which leaves two copies
    # of the class; the ones under test must be the same.
    monkeypatch.setattr("openjarvis.tools.user_approval.UserReply", UserReply)
    monkeypatch.setattr("openjarvis.tools._stubs.UserReply", UserReply)


class _User:
    def __init__(self, *answers):
        self.answers, self.questions = list(answers), []

    def __call__(self, question):
        self.questions.append(question)
        return self.answers.pop(0) if self.answers else False


class _Send(BaseTool):
    tool_id = "send"

    def __init__(self, revisable=True):
        self.sent, self._revisable = [], revisable

    @property
    def spec(self):
        return ToolSpec(name="send", description="", requires_user_approval=True)

    def execute(self, **params):
        raise AssertionError("never called directly")

    def prepare_approval(self, text="hello", **params):
        def run():
            self.sent.append(text)
            return ToolResult(tool_name="send", content="sent", success=True)

        return ApprovalRequest(
            question=f"Send {text}?",
            run=run,
            always_ask=True,
            revise=(
                (lambda change: self.prepare_approval(text=f"{text}+{change}"))
                if self._revisable
                else None
            ),
        )


def _run(tool, user):
    executor = ToolExecutor(
        [tool], interactive=True, confirm_callback=UserConfirmation(user)
    )
    return executor.execute(ToolCall(id="1", name="send", arguments="{}"))


def test_a_reply_that_is_not_a_yes_is_falsy():
    assert not UserReply("yes please")


def test_unclear_answer_is_asked_again_once():
    tool, user = _Send(), _User(UserReply(""), True)
    assert _run(tool, user).success
    assert tool.sent == ["hello"]
    assert user.questions == ["Send hello?", ASK_AGAIN]


def test_two_unclear_answers_are_a_no():
    tool, user = _Send(), _User(UserReply(""), UserReply(""), True)
    assert not _run(tool, user).success
    assert tool.sent == [] and len(user.questions) == 2


def test_a_plain_no_is_not_asked_again():
    tool, user = _Send(), _User(False, True)
    assert not _run(tool, user).success
    assert tool.sent == [] and len(user.questions) == 1


def test_a_change_rewrites_and_asks_about_the_new_text():
    tool, user = _Send(), _User(UserReply("shorter"), True)
    assert _run(tool, user).success
    assert tool.sent == ["hello+shorter"]
    assert user.questions == ["Send hello?", "Send hello+shorter?"]


def test_endless_changes_stop_without_sending():
    tool, user = _Send(), _User(*[UserReply("again")] * 10)
    assert not _run(tool, user).success
    assert tool.sent == [] and len(user.questions) == 4


def test_a_failed_rewrite_sends_nothing():
    tool, user = _Send(), _User(UserReply("shorter"), True)
    original = tool.prepare_approval

    def prepare(**params):
        request = original(**params)

        def broken(change):
            raise RuntimeError("no model")

        request.revise = broken
        return request

    tool.prepare_approval = prepare
    result = _run(tool, user)
    assert not result.success and "no model" in result.content
    assert tool.sent == []


@pytest.mark.parametrize("refused", [True, False])
def test_other_words_never_approve_a_fixed_question(refused):
    # A delete can't be rewritten: "no, the other one" is a no at once, other
    # words are asked about once more.
    tool = _Send(revisable=False)
    user = _User(UserReply("the other one", refused=refused), False)
    assert not _run(tool, user).success
    assert tool.sent == []
    assert len(user.questions) == (1 if refused else 2)


@pytest.mark.parametrize(("accepts", "ending"), [(True, CHANGE_HINT), (False, "OK?")])
def test_the_change_hint_is_only_shown_where_words_can_be_typed(accepts, ending):
    user = _User(True)
    UserConfirmation(user, accepts_changes=accepts).ask_user(
        f"Text to Anna? {CHANGE_HINT}", revisable=True
    )
    assert user.questions == [f"Text to Anna? {ending}"]


def test_ordinary_confirmation_never_sees_a_truthy_reply():
    user = _User(UserReply("maybe"), UserReply("hmm"))
    assert UserConfirmation(user)("Allow it?") is False


def test_unclear_answer_does_not_cover_the_rest_of_the_request():
    user = _User(UserReply(""), UserReply(""), False)
    callback = UserConfirmation(user)
    with callback.request():
        assert not callback.ask_user("first?")
        assert not callback.ask_user("second?")
    assert len(user.questions) == 3
