import pytest

from app.agent import GUEST_INSTRUCTION, GUEST_REMINDER, MIREYA_INSTRUCTION, MIREYA_REMINDER, NOSTALGIA_INSTRUCTION, instructions_for


@pytest.mark.parametrize("mode", ["normal", "invitado"])
def test_invitado(mode):
    text, reminder = instructions_for(mode)
    assert GUEST_INSTRUCTION in text and MIREYA_INSTRUCTION not in text
    assert reminder == GUEST_REMINDER


@pytest.mark.parametrize("mode", ["mireya", "nostalgia"])
def test_mireya(mode):
    text, reminder = instructions_for(mode)
    assert MIREYA_INSTRUCTION in text and GUEST_INSTRUCTION not in text
    assert (NOSTALGIA_INSTRUCTION in text) == (mode == "nostalgia")
    assert reminder == MIREYA_REMINDER
