"""
Tests for keeping a Nest speaker's own start chime silent when the receiver app launches.

A Google speaker plays a chime when an app launches while it is idle, and has no setting
to turn it off. The launch is muted, and the chime given time to end, before the speaker
is unmuted and the media is loaded into the running app.
"""

from __future__ import annotations

import asyncio
from functools import partial
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from music_assistant_models.errors import PlayerUnavailableError
from pychromecast import IDLE_APP_ID
from pychromecast.const import CAST_TYPE_AUDIO, CAST_TYPE_CHROMECAST, CAST_TYPE_GROUP

from music_assistant.providers.chromecast.constants import MASS_APP_ID
from music_assistant.providers.chromecast.player import ChromecastPlayer


def _fake_cast(
    *,
    cast_type: str,
    running_app_id: str | None = IDLE_APP_ID,
    muted: bool = False,
    accept: bool = True,
) -> MagicMock:
    fake = MagicMock()
    fake.mass.loop = asyncio.get_running_loop()
    fake.display_name = "Fake Cast"
    fake.cast_info.cast_type = cast_type
    fake.cc.app_id = running_app_id
    fake.cc.status.volume_muted = muted
    fake.app_quit_sent = False
    fake.config.get_value = MagicMock(return_value=True)
    fake.events = []

    def set_volume_muted(value: bool) -> None:
        fake.events.append(("muted", value))
        fake.cc.status.volume_muted = value

    def launch_app(
        app_id: str,
        *,
        force_launch: bool = False,  # noqa: ARG001
        callback_function: Any = None,
    ) -> None:
        fake.events.append(("launch", app_id))
        if accept:
            fake.cc.app_id = app_id
        callback_function(accept, None)

    fake.cc.set_volume_muted = set_volume_muted
    fake.cc.socket_client.receiver_controller.launch_app = launch_app
    fake.cc.socket_client.receiver_controller.launch_failure.reason = "refused"
    fake._log_launch_failure = partial(ChromecastPlayer._log_launch_failure, fake)
    fake._launch_chime_audible = partial(ChromecastPlayer._launch_chime_audible, fake)
    fake._start_app = partial(ChromecastPlayer._start_app, fake)
    return fake


async def _launch(fake: MagicMock) -> None:
    await ChromecastPlayer._launch_app(cast("ChromecastPlayer", fake))


@pytest.fixture(autouse=True)
def _no_chime_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("music_assistant.providers.chromecast.player.LAUNCH_CHIME_SECONDS", 0)
    monkeypatch.setattr("music_assistant.providers.chromecast.player.APP_LAUNCH_TIMEOUT", 0.01)


async def test_idle_speaker_launches_muted_then_unmutes() -> None:
    """An idle speaker is muted for the launch and unmuted after it."""
    fake = _fake_cast(cast_type=CAST_TYPE_AUDIO)
    await _launch(fake)
    assert fake.events == [("muted", True), ("launch", MASS_APP_ID), ("muted", False)]


async def test_speaker_that_was_off_launches_muted() -> None:
    """A speaker running no app at all chimes too."""
    fake = _fake_cast(cast_type=CAST_TYPE_AUDIO, running_app_id=None)
    await _launch(fake)
    assert fake.events[0] == ("muted", True)
    assert fake.events[-1] == ("muted", False)


async def test_failed_launch_still_unmutes() -> None:
    """A refused launch never leaves the speaker muted."""
    fake = _fake_cast(cast_type=CAST_TYPE_AUDIO, accept=False)
    with pytest.raises(PlayerUnavailableError, match="refused"):
        await _launch(fake)
    assert fake.events[-1] == ("muted", False)


@pytest.mark.parametrize(
    ("cast_type", "running_app_id", "muted"),
    [
        (CAST_TYPE_GROUP, IDLE_APP_ID, False),  # a group has no chime of its own to mute
        (
            CAST_TYPE_CHROMECAST,
            IDLE_APP_ID,
            False,
        ),  # a TV/dongle: no chime, and a mute shows on screen
        (CAST_TYPE_AUDIO, "2DB7CC49", False),  # another app runs: switching apps makes no chime
        (CAST_TYPE_AUDIO, IDLE_APP_ID, True),  # muted by the user: never unmute it
    ],
)
async def test_launch_is_not_muted_without_an_audible_chime(
    cast_type: str, running_app_id: str, muted: bool
) -> None:
    """Groups, video devices, a running app and a user's mute launch unmuted and untouched."""
    fake = _fake_cast(cast_type=cast_type, running_app_id=running_app_id, muted=muted)
    await _launch(fake)
    assert fake.events == [("launch", MASS_APP_ID)]
