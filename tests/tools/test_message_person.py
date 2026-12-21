"""message_person: finds the person, writes the message, asks once, sends."""

from __future__ import annotations

import json

import pytest

from openjarvis.core.config import SmsConfig
from openjarvis.core.types import ToolCall, ToolResult
from openjarvis.security.taint import TaintLabel, TaintSet, check_taint
from openjarvis.tools._stubs import ToolExecutor
from openjarvis.tools.message_person import (
    Brief,
    Draft,
    MessageError,
    MessagePersonTool,
    MissingFact,
    Recipient,
    Writer,
    pick_recipient,
    read_draft,
    writer_messages,
)
from openjarvis.tools.message_request import user_request
from openjarvis.tools.sms_tools import SmsSendTool
from openjarvis.tools.user_approval import CHANGE_HINT, UserConfirmation, UserReply


@pytest.fixture(autouse=True)
def _one_copy_of_each_class(monkeypatch):
    # Some tests reload every tool module in place, which leaves these names
    # pointing at new classes; pin them to the ones imported here.
    module = "openjarvis.tools.message_person"
    for cls in (Brief, Draft, MessageError, MissingFact, Recipient):
        monkeypatch.setattr(f"{module}.{cls.__name__}", cls)
    for where in ("user_approval", "_stubs"):
        monkeypatch.setattr(f"openjarvis.tools.{where}.UserReply", UserReply)


def _person(name, *phones, emails=()):
    return name, {
        "phoneNumbers": [
            {"canonicalForm": p.split("/")[0], "type": (p.split("/") + [""])[1]}
            for p in phones
        ],
        "emailAddresses": [{"value": e} for e in emails],
    }


CONTACTS = [
    _person("Chris K", "+306900000001/mobile"),
    _person("Chris Papas", "+306900000002/mobile", emails=["papas@example.com"]),
    _person("Μαρία Λ", "+306900000003/mobile", emails=["maria@example.com"]),
    _person("Anna", "+302100000001/home", "+306900000004/mobile"),
    _person("Office", "+302100000002/work", "+302100000003/home"),
    _person("Eleni", emails=["eleni@example.com"]),
    _person("Ghost"),
]


class _User:
    def __init__(self, *answers):
        self.answers, self.questions = list(answers), []

    def __call__(self, question):
        self.questions.append(question)
        return self.answers.pop(0) if self.answers else False


class _Sms(SmsSendTool):
    def __init__(self, tmp_path):
        env = tmp_path / "textbee.env"
        env.write_text("TEXTBEE_API_KEY=k\n")
        super().__init__(config=SmsConfig(env_file=str(env)))
        self.sent = []

    def _send(self, key, base, number, text, who):
        self.sent.append((number, text))
        return ToolResult(tool_name="sms_send", content="Sent.", success=True)


class _Email:
    def __init__(self):
        self.sent = []

    def execute(self, **params):
        self.sent.append(params)
        return ToolResult(tool_name="gmail_send_email", content="Sent.", success=True)


class _World:
    def __init__(self, tmp_path):
        self.briefs, self.calendar_reads = [], 0
        self.sms, self.email = _Sms(tmp_path), _Email()
        self.tool = MessagePersonTool(
            writer=self.write,
            contacts=lambda: CONTACTS,
            calendar=self.calendar,
            sms=self.sms,
            email=self.email,
            user_name="Sam",
        )

    def write(self, brief):
        self.briefs.append(brief)
        return Draft(f"Draft {len(self.briefs)}", "Hello")

    def calendar(self):
        self.calendar_reads += 1
        return "When: Friday\nDentist"

    def say(self, request, *answers, opened_by="", **args):
        user = _User(*answers)
        executor = ToolExecutor(
            [self.tool],
            interactive=True,
            confirm_callback=UserConfirmation(user, accepts_changes=True),
        )
        with user_request(request, opened_by):
            result = executor.execute(
                ToolCall(id="1", name="message_person", arguments=json.dumps(args))
            )
        return result, user.questions


@pytest.fixture
def world(tmp_path):
    return _World(tmp_path)


def test_one_yes_sends_the_exact_text_that_was_read_out(world):
    result, questions = world.say("send a message to Chris K", True, person="Chris K")
    assert result.success
    assert questions == [f'Text to Chris K: "Draft 1" {CHANGE_HINT}']
    assert world.sms.sent == [("+306900000001", "Draft 1")]


@pytest.mark.parametrize("answer", [False, None, UserReply("")])
def test_anything_but_a_yes_sends_nothing(world, answer):
    result, _ = world.say("text Chris K hi", answer, person="Chris K")
    assert not result.success and world.sms.sent == []


def test_a_change_is_written_in_and_asked_about(world):
    result, questions = world.say(
        "text Chris K hi", UserReply("make it shorter"), True, person="Chris K"
    )
    assert result.success and len(questions) == 2
    assert (world.briefs[1].previous, world.briefs[1].change) == (
        "Draft 1",
        "make it shorter",
    )
    assert world.sms.sent == [("+306900000001", "Draft 2")]


def test_an_automatic_yes_never_counts(world):
    executor = ToolExecutor(
        [world.tool], interactive=True, confirm_callback=lambda prompt: True
    )
    result = executor.execute(
        ToolCall(id="1", name="message_person", arguments='{"person": "Chris K"}')
    )
    assert not result.success and world.sms.sent == [] and world.briefs == []


# -- SMS unless the user said email ----------------------------------------------


def test_the_model_cannot_choose_email(world):
    world.say("send a message to Chris Papas", True, person="Chris Papas", via="email")
    assert world.email.sent == []
    assert world.sms.sent == [("+306900000002", "Draft 1")]


def test_email_when_the_user_says_so_even_if_the_model_forgets(world):
    _, questions = world.say("email Maria hello", True, person="Μαρία")
    assert world.sms.sent == []
    assert world.email.sent == [
        {"to": "maria@example.com", "subject": "Hello", "body": "Draft 1"}
    ]
    assert questions[0].startswith('Email to Μαρία Λ, subject "Hello": "Draft 1"')


def test_only_an_email_address_is_reported_not_used(world):
    result, questions = world.say("text Eleni hi", True, person="Eleni", via="email")
    assert not result.success and questions == []
    assert "only an email address" in result.content
    assert world.email.sent == []


def test_yes_to_the_offer_to_email_instead_works(world):
    world.say("yes", True, person="Eleni", via="email", about="say hi")
    assert world.email.sent[0]["to"] == "eleni@example.com"


# -- who --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("said", "number"),
    [
        ("Chris K", "+306900000001"),
        ("chris k.", "+306900000001"),
        ("Papas", "+306900000002"),
        ("μαρια", "+306900000003"),
        ("Anna", "+306900000004"),  # the mobile, not the home number
    ],
)
def test_picks_the_right_number(said, number):
    assert pick_recipient(said, "sms", CONTACTS).address == number


@pytest.mark.parametrize(
    ("said", "message"),
    [
        ("Chris", "Several contacts match 'Chris': Chris K, Chris Papas"),
        ("Chris Z", "closest names are: Chris K, Chris Papas"),
        ("Zed", "no contact called 'Zed'"),
        ("Office", "more than one phone number"),
        ("Ghost", "Ghost has no phone number"),
        ("", "who the message is for"),
    ],
)
def test_never_guesses(said, message):
    with pytest.raises(MessageError, match=message.replace("(", r"\(")):
        pick_recipient(said, "sms", CONTACTS)


def test_two_people_with_the_same_name_are_told_apart():
    twins = [_person("Chris K", "+301"), _person("Chris K", "+302")]
    with pytest.raises(MessageError, match=r"Chris K \(\+301\), Chris K \(\+302\)"):
        pick_recipient("Chris K", "sms", twins)


def test_a_number_is_used_as_given_and_shown(world):
    _, questions = world.say("text the number hi", True, person="+30 690 000 0001")
    assert questions[0].startswith("Text to Chris K (+306900000001):")
    assert world.sms.sent == [("+306900000001", "Draft 1")]


# -- what -------------------------------------------------------------------------


def _prompt(**fields):
    base = {"to_name": "Chris K", "via": "sms", "request": "", "user_name": "Sam"}
    system, user = writer_messages(Brief(**{**base, **fields}))
    return system.content, user.content


def test_writes_as_jarvis_on_the_users_behalf():
    system, user = _prompt(request="ask Chris K for the homework", user_pronoun="he")
    assert "You are Jarvis, Sam's AI assistant" in system
    assert "on behalf of Sam" in system
    assert "'he'" in system
    assert "first person" not in system
    # The user's words are an order to Jarvis, not text for the message.
    assert "instruction" in user and "ask Chris K for the homework" in user


def test_without_a_name_or_pronoun_nothing_is_made_up():
    system, _ = _prompt(request="ask Chris K for the homework", user_name="")
    assert "You are Jarvis, a personal AI assistant" in system
    assert "'they'" in system


def test_emails_are_signed_by_jarvis():
    system, _ = _prompt(request="email Chris K", via="email")
    assert "the signature 'Jarvis, on behalf of Sam'" in system


@pytest.mark.parametrize(
    "request_text",
    [
        "send a message to Chris K introducing yourself",
        "can you send a message to Chris P, it reducing yourself?",
        "create a message of your own, introduce yourself",
    ],
)
def test_an_introduction_says_what_jarvis_does(request_text):
    assert "what you do for Sam" in _prompt(request=request_text)[0]
    assert "what you do for Sam" not in _prompt(request="text Chris K hello")[0]


def test_the_request_survives_a_question_in_between(world):
    # Seen live: "which number?" "the first one." -> "I want him to send homework"
    world.say(
        "the first one.",
        True,
        opened_by="tell Chris K that I want him to send homework",
        person="Chris K",
        about="I want him to send homework",
    )
    brief = world.briefs[0]
    assert brief.request == "tell Chris K that I want him to send homework"
    assert brief.answer == "the first one."
    _, user = _prompt(request=brief.request, answer=brief.answer)
    assert brief.request in user and brief.answer in user


def test_yes_to_emailing_instead_beats_the_original_text_request(world):
    args = dict(opened_by="text Chris Papas hello", person="Chris Papas")
    world.say("yes", via="email", **args)
    world.say("yes", **args)
    assert [b.via for b in world.briefs] == ["email", "sms"]
    world.say("no, text him", opened_by="email Chris Papas", person="Chris Papas")
    assert world.briefs[2].via == "sms"


def test_an_answer_keeps_the_email_and_calendar_of_its_request(world):
    world.say(
        "the second one",
        opened_by="email Chris Papas why I can't come on Friday",
        person="Chris Papas",
    )
    assert world.briefs[0].via == "email" and world.calendar_reads == 1


def test_an_introduction_uses_only_the_users_words(world):
    world.say(
        "can you improve? Send a message to Chris K Introducing yourself?",
        person="Chris K",
        about="Hi, I'm your new assistant",
    )
    assert world.briefs[0].about == ""
    assert world.briefs[0].request == "Send a message to Chris K Introducing yourself?"


def test_calendar_only_when_a_reason_or_time_is_needed(world):
    world.say("send a message to Chris K", person="Chris K")
    assert world.calendar_reads == 0 and world.briefs[0].calendar == ""
    world.say("tell Chris K why I can't come on Friday", person="Chris K")
    assert world.calendar_reads == 1 and "Dentist" in world.briefs[1].calendar


def test_the_calendar_beats_the_models_guess_at_a_reason(world):
    world.say(
        "tell Chris K why I can't come on Friday",
        person="Chris K",
        about="I have meetings all day",
    )
    assert world.briefs[0].about == ""


def test_the_models_notes_never_open_the_calendar(world):
    # Seen on the local model: a dentist appointment ended up in a hello.
    world.say(
        "send a message to Chris K, introducing yourself",
        person="Chris K",
        about="I help with meetings and planning. Feel free to ask when you want.",
    )
    world.say(
        "send a message to Chris K",
        person="Chris K",
        about="I can't say when I'm free, see my calendar",
    )
    assert world.calendar_reads == 0


@pytest.mark.parametrize("fails_on", [1, 2])
def test_every_failure_says_nothing_was_sent(world, fails_on):
    def write(brief):
        world.briefs.append(brief)
        if len(world.briefs) == fails_on:
            raise RuntimeError("secret details")
        return Draft("Hi")

    world.tool._writer = write
    result, _ = world.say(
        "text Chris K hi", UserReply("shorter"), True, person="Chris K"
    )
    assert "NO MESSAGE WAS SENT" in result.content
    assert "secret details" not in result.content
    assert not result.success and world.sms.sent == []


def test_drafts_are_cleaned():
    assert read_draft('<think>x</think>"Hi Chris!"', "sms").text == "Hi Chris!"
    assert read_draft("Message: Hi", "sms").text == "Hi"
    assert read_draft("Subject: Friday\n\nHi Maria,\nSorry.", "email") == Draft(
        "Hi Maria,\nSorry.", "Friday"
    )
    for bad in ("", "Hi, this is [Your Name]"):
        with pytest.raises(MessageError):
            read_draft(bad, "sms")


def test_a_missing_fact_is_looked_up_not_invented(world):
    def write(brief):
        return read_draft("NEED: tomorrow's weather.", brief.via)

    world.tool._writer = write
    result, questions = world.say("text Chris K the weather", True, person="Chris K")
    assert not result.success and questions == [] and world.sms.sent == []
    assert "tomorrow's weather" in result.content
    assert "call message_person again" in result.content


def test_writer_retries_once_then_gives_up():
    class Engine:
        def __init__(self, *replies):
            self.replies, self.calls = list(replies), 0

        def generate(self, messages, **kwargs):
            self.calls += 1
            assert kwargs["chat_template_kwargs"] == {"enable_thinking": False}
            return {"content": self.replies.pop(0), "finish_reason": "stop"}

    brief = Brief(to_name="Chris K", via="sms", request="hi")
    assert Writer(Engine("Hi [name]", "Hi Chris"), "m")(brief).text == "Hi Chris"
    with pytest.raises(MessageError, match="Writing the message failed"):
        Writer(Engine("", ""), "m")(brief)


def test_the_name_is_not_said_twice_in_a_row():
    class Engine:
        def generate(self, messages, **kwargs):
            return {"content": "I write on behalf of Sam. Sam wants Sam's book."}

    def text(pronoun):
        brief = Brief("Chris K", "sms", "hi", user_name="Sam", user_pronoun=pronoun)
        return Writer(Engine(), "m")(brief).text

    assert text("he") == "I write on behalf of Sam. He wants Sam's book."
    assert text("") == "I write on behalf of Sam. Sam wants Sam's book."


def test_secrets_are_never_messaged():
    assert check_taint("message_person", TaintSet.from_labels(TaintLabel.SECRET))


def test_registered_with_its_config_section():
    from openjarvis.core.config import JarvisConfig
    from openjarvis.tools import _BUILTIN_TOOL_MODULES

    # The registry itself is emptied between tests.
    assert "message_person" in _BUILTIN_TOOL_MODULES
    assert JarvisConfig().messages.user_name == ""
    assert JarvisConfig().messages.user_pronoun == ""
