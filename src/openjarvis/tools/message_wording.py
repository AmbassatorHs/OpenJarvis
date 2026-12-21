"""How Jarvis words a message it sends for the user (SMS and email).

Shared by ``sms_send`` and ``gmail_send_email`` so both follow the same rule:
from the gist the user gives, Jarvis writes the message itself, using facts
from the user's calendar and emails and never inventing any.
"""

from __future__ import annotations

WRITE_IT_YOURSELF = (
    "If the user gives only the gist (e.g. 'tell Maria why I can't go'), write "
    "the message yourself, as the user in the first person: short and natural, "
    "in the language the user spoke to you. Write as Jarvis only when asked to "
    "introduce yourself. Base the "
    "reasons and details on the user's calendar (check what clashes) or emails. "
    "Never invent a reason, plan or fact that is not there: if you find "
    "nothing, keep it general (e.g. 'something came up'). Don't ask the user "
    "for the wording first: they see the exact text and can change it before "
    "it is sent."
)
