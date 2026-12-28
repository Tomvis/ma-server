"""Tests for the library sync when a provider gives an album a new id."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Mapping
from typing import TYPE_CHECKING, Any

import pytest
from music_assistant_models.config_entries import ProviderConfig
from music_assistant_models.enums import MediaType, ProviderFeature, ProviderType
from music_assistant_models.errors import MediaNotFoundError
from music_assistant_models.media_items import Album, Artist, ProviderMapping, Track, UniqueList
from music_assistant_models.provider import ProviderManifest

from music_assistant.constants import (
    CONF_ENTRY_LIBRARY_SYNC_DELETIONS,
    CONF_ENTRY_LIBRARY_SYNC_TRACKS,
    DB_TABLE_TRACKS,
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


async def _track_row(mass: MusicAssistant, prov_track_id: str) -> Mapping[str, Any] | None:
    track = await mass.music.tracks.get_library_item_by_prov_id(prov_track_id, _INSTANCE)
    if track is None:
        return None
    return await mass.music.database.get_row(DB_TABLE_TRACKS, {"item_id": int(track.item_id)})


async def test_tracks_survive_a_new_album_id(
    mass: MusicAssistant, provider: _FakeFileProvider
) -> None:
    """An album with a new id on the provider keeps its library tracks and their plays."""
    old = _album("alb-old", "Album (Deluxe)")
    provider.library_albums = [old]
    provider.library_tracks = [_track("t1", 1, old), _track("t2", 2, old)]
    await _sync(provider)
    before = await _track_row(mass, "t1")
    assert before is not None
    await mass.music.database.update(
        DB_TABLE_TRACKS, {"item_id": before["item_id"]}, {"play_count": 7}
    )
    old_id = await _album_db_id(mass, "alb-old")

    new = _album("alb-new", "Album")
    provider.library_albums = [new]
    provider.library_tracks = [_track("t1", 1, new), _track("t2", 2, new)]
    await _sync(provider)

    after = await _track_row(mass, "t1")
    assert after is not None
    assert (after["item_id"], after["play_count"]) == (before["item_id"], 7)
    assert await _album_track_ids(mass, await _album_db_id(mass, "alb-new")) == {"t1", "t2"}
    with pytest.raises(MediaNotFoundError):
        await mass.music.albums.get_library_item(old_id)


async def test_tracks_of_a_deleted_album_are_removed(
    mass: MusicAssistant, provider: _FakeFileProvider
) -> None:
    """Tracks that are gone from the provider together with their album leave the library."""
    album = _album("alb-1", "Album")
    provider.library_albums = [album]
    provider.library_tracks = [_track("t1", 1, album)]
    await _sync(provider)

    provider.library_albums = []
    provider.library_tracks = []
    await _sync(provider)

    assert await _track_row(mass, "t1") is None


async def test_a_deleted_album_takes_its_tracks_when_tracks_are_not_synced(
    mass: MusicAssistant, provider: _FakeFileProvider
) -> None:
    """Without a track sync to remove them, the tracks go together with their album."""
    album = _album("alb-1", "Album")
    provider.library_albums = [album]
    provider.library_tracks = [_track("t1", 1, album)]
    await _sync(provider)

    provider.settings[CONF_ENTRY_LIBRARY_SYNC_TRACKS.key] = False
    provider.library_albums = []
    await provider.sync_library(MediaType.ALBUM)

    assert await _track_row(mass, "t1") is None
