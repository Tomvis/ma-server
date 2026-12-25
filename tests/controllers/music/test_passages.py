"""Tests for leaving intros, interludes and the like out of mixes (MUSIC-278)."""

from __future__ import annotations

import pytest
from music_assistant_models.enums import SortField
from music_assistant_models.media_items import Artist, ProviderMapping, Track, UniqueList

from music_assistant.constants import DB_TABLE_TRACK_PASSAGES
from music_assistant.controllers.music.passages import without_passages
from music_assistant.mass import MusicAssistant

INSTANCE = "opensubsonic--tom"


@pytest.fixture(name="mass")
def mass_fixture(music_mass: MusicAssistant) -> MusicAssistant:
    """Run on a library-only instance: these tests only touch the library."""
    return music_mass


def _mapping(item_id: str, instance: str = INSTANCE) -> ProviderMapping:
    return ProviderMapping(
        item_id=item_id,
        provider_domain=instance.split("--", maxsplit=1)[0],
        provider_instance=instance,
        in_library=True,
    )


async def _add_track(mass: MusicAssistant, name: str, *mappings: ProviderMapping) -> Track:
    """Add a library track with the given provider mappings."""
    artist = await mass.music.artists.add_item_to_library(
        Artist(
            item_id="0",
            provider="library",
            name=f"{name} Artist",
            provider_mappings={_mapping(f"{name}-artist")},
        )
    )
    return await mass.music.tracks.add_item_to_library(
        Track(
            item_id="0",
            provider="library",
            name=name,
            provider_mappings=set(mappings),
            artists=UniqueList([artist]),
        )
    )


@pytest.mark.parametrize("sort_field", [SortField.RANDOM, SortField.RANDOM_PLAY_COUNT])
async def test_library_items_leave_out_passages_on_request(
    mass: MusicAssistant, sort_field: SortField
) -> None:
    """Only a listing that asks for it leaves out the passages, and fills its limit with songs."""
    await _add_track(mass, "Song", _mapping("song"))
    await _add_track(mass, "Intro", _mapping("intro"), _mapping("t1", "tidal--x"))
    # the same id on another instance is another track
    await _add_track(mass, "Other Song", _mapping("intro", "opensubsonic--lera"))
    await mass.music.tracks.passages.set_role(INSTANCE, "intro", "intro")

    for _ in range(5):
        mix = await mass.music.tracks.library_items(
            sort_field=sort_field, limit=2, summary=False, exclude_passages=True
        )
        assert {track.name for track in mix} == {"Song", "Other Song"}
    everything = await mass.music.tracks.library_items(sort_field=sort_field)
    assert {track.name for track in everything} == {"Song", "Intro", "Other Song"}


async def test_without_passages_matches_library_and_provider_tracks(mass: MusicAssistant) -> None:
    """A passage is recognized by any of its provider mappings."""
    song = await _add_track(mass, "Song", _mapping("song"))
    intro = await _add_track(mass, "Intro", _mapping("intro"), _mapping("t1", "tidal--x"))
    provider_intro = Track(
        item_id="intro", provider=INSTANCE, name="Intro", provider_mappings={_mapping("intro")}
    )
    await mass.music.tracks.passages.set_role(INSTANCE, "intro", "intro")

    assert without_passages(mass, [intro, song, provider_intro]) == [song]


async def test_roles_survive_a_restart_and_follow_the_tags(mass: MusicAssistant) -> None:
    """Roles are stored, updated and forgotten in the database as well as in memory."""
    passages = mass.music.tracks.passages
    await passages.set_role(INSTANCE, "a", "intro")
    await passages.set_role(INSTANCE, "b", "skit")
    await passages.set_role(INSTANCE, "b", "interlude")
    await passages.set_role(INSTANCE, "c", None)
    await passages.set_role("tidal--x", "d", "outro")

    passages.roles = {}
    await passages.load()
    assert passages.roles == {
        (INSTANCE, "a"): "intro",
        (INSTANCE, "b"): "interlude",
        ("tidal--x", "d"): "outro",
    }

    await passages.set_role(INSTANCE, "a", None)
    await passages.remove_provider("tidal--x")
    assert passages.roles == {(INSTANCE, "b"): "interlude"}
    assert await mass.music.database.get_count(DB_TABLE_TRACK_PASSAGES) == 1
