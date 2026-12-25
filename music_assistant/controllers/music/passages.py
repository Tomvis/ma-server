"""Tracks that are a passage of their album (intro, interlude, outro, skit, silence)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from music_assistant.constants import DB_TABLE_PROVIDER_MAPPINGS, DB_TABLE_TRACK_PASSAGES

if TYPE_CHECKING:
    from collections.abc import Iterable

    from music_assistant_models.media_items import Track

    from music_assistant import MusicAssistant

# WHERE condition of a library tracks query that leaves out the passages
NOT_A_PASSAGE_SQL: Final[str] = (
    f"tracks.item_id NOT IN (SELECT {DB_TABLE_PROVIDER_MAPPINGS}.item_id "
    f"FROM {DB_TABLE_TRACK_PASSAGES} JOIN {DB_TABLE_PROVIDER_MAPPINGS} "
    f"ON {DB_TABLE_PROVIDER_MAPPINGS}.provider_instance = {DB_TABLE_TRACK_PASSAGES}.provider "
    f"AND {DB_TABLE_PROVIDER_MAPPINGS}.provider_item_id = {DB_TABLE_TRACK_PASSAGES}.item_id "
    f"AND {DB_TABLE_PROVIDER_MAPPINGS}.media_type = 'track')"
)


class TrackPassages:
    """
    The provider tracks known to be a passage, kept in the library database.

    Mixes leave these tracks out; the album itself still plays them.
    """

    def __init__(self, mass: MusicAssistant) -> None:
        """Initialize without any passages; load() reads the stored ones."""
        self.mass = mass
        # role per (provider instance id, provider item id)
        self.roles: dict[tuple[str, str], str] = {}

    async def load(self) -> None:
        """Read the stored passages from the library database."""
        rows = await self.mass.music.database.get_rows(DB_TABLE_TRACK_PASSAGES, limit=0)
        self.roles = {(row["provider"], row["item_id"]): row["role"] for row in rows}

    async def set_role(self, provider_instance: str, item_id: str, role: str | None) -> None:
        """
        Store what kind of passage a provider track is.

        :param provider_instance: The instance ID of the provider the track is on.
        :param item_id: The provider's ID of the track.
        :param role: The kind of passage, None when the track is an ordinary song.
        """
        key = (provider_instance, item_id)
        if self.roles.get(key) == role:
            return
        match = {"provider": provider_instance, "item_id": item_id}
        if role is None:
            await self.mass.music.database.delete(DB_TABLE_TRACK_PASSAGES, match)
            self.roles.pop(key, None)
            return
        await self.mass.music.database.upsert(DB_TABLE_TRACK_PASSAGES, {**match, "role": role})
        self.roles[key] = role

    async def remove_provider(self, provider_instance: str) -> None:
        """
        Forget the passages of a removed provider.

        :param provider_instance: The instance ID of the removed provider.
        """
        await self.mass.music.database.delete(
            DB_TABLE_TRACK_PASSAGES, {"provider": provider_instance}
        )
        self.roles = {key: role for key, role in self.roles.items() if key[0] != provider_instance}


def without_passages(mass: MusicAssistant, tracks: Iterable[Track]) -> list[Track]:
    """
    Return the tracks that are not a passage of their album.

    :param mass: The MusicAssistant instance.
    :param tracks: The tracks to pick from, on the library or on a provider.
    """
    roles = mass.music.tracks.passages.roles
    return [
        track
        for track in tracks
        if not any(
            (mapping.provider_instance, mapping.item_id) in roles
            for mapping in track.provider_mappings
        )
    ]
