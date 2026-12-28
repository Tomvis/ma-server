"""Tests for the library sync when a provider moves a track to another album."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest
from music_assistant_models.config_entries import ProviderConfig
from music_assistant_models.enums import MediaType, ProviderFeature, ProviderType
from music_assistant_models.media_items import Album, Artist, ProviderMapping, Track, UniqueList
from music_assistant_models.provider import ProviderManifest

from music_assistant.constants import (
    CONF_ENTRY_LIBRARY_SYNC_DELETIONS,
    CONF_ENTRY_LIBRARY_SYNC_TRACKS,
)
from music_assistant.models.music_provider import MusicProvider

if TYPE_CHECKING:
    from music_assistant.mass import MusicAssistant

_DOMAIN = "fake_files"
_INSTANCE = "fake_files--instance"


class _FakeFileProvider(MusicProvider):
    """File-backed provider that serves a mutable canned library."""

    def __init__(
        self,
        mass: MusicAssistant,
        manifest: ProviderManifest,
        config: ProviderConfig,
    ) -> None:
        super().__init__(mass, manifest, config)
        self.settings: dict[str, bool] = {}
        self.library_albums: list[Album] = []
        self.library_tracks: list[Track] = []

    @property
    def supported_features(self) -> set[ProviderFeature]:
        return {ProviderFeature.LIBRARY_ALBUMS, ProviderFeature.LIBRARY_TRACKS}

    @property
    def is_streaming_provider(self) -> bool:
        return False

    def library_supported(self, media_type: MediaType) -> bool:
        return media_type in (MediaType.ALBUM, MediaType.TRACK)

    async def get_library_albums(self) -> AsyncGenerator[Album]:
        for album in self.library_albums:
            yield album

    async def get_library_tracks(self) -> AsyncGenerator[Track]:
        for track in self.library_tracks:
            yield track


def _mapping(item_id: str) -> ProviderMapping:
    return ProviderMapping(
        item_id=item_id, provider_domain=_DOMAIN, provider_instance=_INSTANCE, available=True
    )


_ARTIST = Artist(
    item_id="artist-1",
    provider=_INSTANCE,
    name="Test Artist",
    provider_mappings={_mapping("artist-1")},
)


def _album(item_id: str, name: str, version: str = "") -> Album:
    return Album(
        item_id=item_id,
        provider=_INSTANCE,
        name=name,
        version=version,
        artists=UniqueList([_ARTIST]),
        provider_mappings={_mapping(item_id)},
    )


def _track(item_id: str, number: int, album: Album) -> Track:
    return Track(
        item_id=item_id,
        provider=_INSTANCE,
        name=f"Song {number}",
        duration=200,
        artists=UniqueList([_ARTIST]),
        album=album,
        disc_number=1,
        track_number=number,
        provider_mappings={_mapping(item_id)},
    )


@pytest.fixture
async def provider(
    mass: MusicAssistant, monkeypatch: pytest.MonkeyPatch
) -> AsyncGenerator[_FakeFileProvider]:
    """Register a fake file-backed provider with library sync deletions enabled."""
    manifest = ProviderManifest(
        type=ProviderType.MUSIC,
        domain=_DOMAIN,
        name="Fake files",
        description="Fake file-backed provider for sync tests",
        codeowners=["@music-assistant"],
    )
    config = ProviderConfig(
        values={}, type=ProviderType.MUSIC, domain=_DOMAIN, instance_id=_INSTANCE, name="Fake"
    )

    settings = {
        CONF_ENTRY_LIBRARY_SYNC_DELETIONS.key: True,
        CONF_ENTRY_LIBRARY_SYNC_TRACKS.key: True,
    }
    monkeypatch.setattr(config, "get_value", lambda key, *_: settings.get(key, False))
    prov = _FakeFileProvider(mass, manifest, config)
    prov.settings = settings
    prov.available = True
    mass._providers[prov.instance_id] = prov
    # tracks are only synced when available, which needs the provider in the cache
    await mass._update_available_providers_cache()
    try:
        yield prov
    finally:
        mass._providers.pop(prov.instance_id, None)


async def _sync(provider: _FakeFileProvider) -> None:
    await provider.sync_library(MediaType.ALBUM)
    await provider.sync_library(MediaType.TRACK)


async def _album_db_id(mass: MusicAssistant, prov_album_id: str) -> int:
    album = await mass.music.albums.get_library_item_by_prov_id(prov_album_id, _INSTANCE)
    assert album is not None
    return int(album.item_id)


async def _album_track_ids(mass: MusicAssistant, db_id: int) -> set[str]:
    tracks = await mass.music.albums.get_library_album_tracks(db_id)
    return {mapping.item_id for track in tracks for mapping in track.provider_mappings}


async def test_a_track_moved_to_another_album_is_relinked(
    mass: MusicAssistant, provider: _FakeFileProvider
) -> None:
    """A track that a retag moves to another album leaves its old album in the library."""
    first, second = _album("alb-1", "First"), _album("alb-2", "Second")
    provider.library_albums = [first, second]
    provider.library_tracks = [_track("t1", 1, first), _track("t2", 2, first)]
    await _sync(provider)
    track = await mass.music.tracks.get_library_item_by_prov_id("t2", _INSTANCE)
    assert track is not None

    provider.library_tracks = [_track("t1", 1, first), _track("t2", 1, second)]
    await _sync(provider)

    moved = await mass.music.tracks.get_library_item_by_prov_id("t2", _INSTANCE)
    assert moved is not None
    assert moved.item_id == track.item_id
    assert await _album_track_ids(mass, await _album_db_id(mass, "alb-1")) == {"t1"}
    assert await _album_track_ids(mass, await _album_db_id(mass, "alb-2")) == {"t2"}


async def test_a_moved_track_with_another_copy_keeps_its_old_album(
    mass: MusicAssistant, provider: _FakeFileProvider
) -> None:
    """The old album stays linked when another copy of the track can still be on it."""
    first, second = _album("alb-1", "First"), _album("alb-2", "Second")
    provider.library_albums = [first, second]
    provider.library_tracks = [_track("t1", 1, first)]
    await _sync(provider)
    track = await mass.music.tracks.get_library_item_by_prov_id("t1", _INSTANCE)
    assert track is not None
    await mass.music.tracks.add_provider_mapping(track.item_id, _mapping("t1-copy"))

    provider.library_tracks = [
        _track("t1", 1, second),
        _track("t1-copy", 1, first),
    ]
    await _sync(provider)

    for album in ("alb-1", "alb-2"):
        assert "t1" in await _album_track_ids(mass, await _album_db_id(mass, album))


async def test_an_unchanged_library_updates_no_tracks(
    mass: MusicAssistant, provider: _FakeFileProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second sync of the same listing leaves the library tracks alone."""
    album = _album("alb-1", "First")
    provider.library_albums = [album]
    provider.library_tracks = [_track("t1", 1, album)]
    await _sync(provider)

    unlink = AsyncMock()
    monkeypatch.setattr(mass.music.tracks, "unlink_previous_albums", unlink)
    await _sync(provider)

    unlink.assert_not_awaited()
