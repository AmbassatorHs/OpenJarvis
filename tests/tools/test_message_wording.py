"""The send tools tell the model to write the message itself from the gist."""

from __future__ import annotations

import pytest

from openjarvis.core.config import SmsConfig
from openjarvis.tools.google_live import GmailSendTool
from openjarvis.tools.message_wording import WRITE_IT_YOURSELF
from openjarvis.tools.sms_tools import SmsSendTool


@pytest.mark.parametrize(
    "tool", [SmsSendTool(config=SmsConfig()), GmailSendTool()], ids=["sms", "email"]
)
def test_send_tools_carry_the_rule(tool):
    assert WRITE_IT_YOURSELF in tool.spec.description


def test_rule_forbids_invented_reasons_and_asking_for_wording():
    rule = WRITE_IT_YOURSELF.lower()
    assert "calendar" in rule
    assert "never invent" in rule
    assert "don't ask the user for the wording" in rule
