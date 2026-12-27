"""Manage MediaItems of type Album."""

from __future__ import annotations

import contextlib
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from itertools import groupby
from time import time
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, cast
from urllib.parse import urlencode

import aiohttp
from music_assistant_models.auth import Scope
from music_assistant_models.enums import (
    AlbumType,
    EventType,
    ExternalID,
    ListingType,
    MediaType,
    ProviderFeature,
    SortDirection,
    SortField,
)
from music_assistant_models.errors import (
    InsufficientPermissions,
    InvalidDataError,
    InvalidProviderID,
    InvalidProviderURI,
    LoginFailed,
    MediaNotFoundError,
    MusicAssistantError,
    ProviderUnavailableError,
)
from music_assistant_models.helpers import create_safe_string, create_uri
from music_assistant_models.media_items import (
    Album,
    AlbumSummary,
    Artist,
    ItemMapping,
    ProviderMapping,
    Track,
    UniqueList,
)
from music_assistant_models.media_items.metadata import CriticalReception, MediaItemMetadata

from music_assistant.constants import (
    DB_TABLE_ALBUM_ARTISTS,
    DB_TABLE_ALBUM_LISTEN_LATER,
    DB_TABLE_ALBUM_TRACKS,
    DB_TABLE_ALBUMS,
)
from music_assistant.controllers.music.constants import (
    CACHE_CATEGORY_MISSING_ALBUM_COPIES,
    MATCH_SEARCH_LIMIT,
    MISSING_ALBUM_COPY_CACHE_EXPIRATION,
)
from music_assistant.controllers.music.helpers import (
    copy_search_providers,
    fill_track_from_recording,
    mappings_within_sources,
    metadata_for_update,
    provider_mappings_for_update,
    provider_mappings_from_urls,
    search_name_match_clause,
)
from music_assistant.controllers.music.listing import apply_listing, resolve_listing_sort
from music_assistant.controllers.music.listing_cache import Listing, cached_listing
from music_assistant.controllers.music.sorting import get_default_direction
from music_assistant.controllers.provider_proxy.aggregate import AggregateEvidence
from music_assistant.controllers.webserver.helpers.auth_middleware import get_current_user
from music_assistant.helpers.compare import (
    ALBUM_RETAIL_SUFFIX_KEYS,
    AlbumMatchEvidence,
    album_tracks_have_positions,
    compare_album_evidence,
    compare_artists,
    compare_strings,
    is_explicit_album,
    loose_compare_strings,
    strip_album_retail_suffix,
)
from music_assistant.helpers.critical_reception import critical_reception_for_update
from music_assistant.helpers.database import UNSET
from music_assistant.helpers.datetime import utc_timestamp
from music_assistant.helpers.external_ids import (
    barcode_to_upc,
    is_valid_barcode,
    is_valid_isrc,
    normalize_external_id,
)
from music_assistant.helpers.json import json_loads, serialize_to_json
from music_assistant.helpers.logging import log_once
from music_assistant.helpers.tags import ACCOLADE_KINDS
from music_assistant.helpers.uri import parse_uri, share_url_provider
from music_assistant.helpers.util import try_parse_float
from music_assistant.models.music_provider import (
    PROVIDER_FETCH_ERRORS,
    MusicProvider,
    provider_fetch_log_level,
)
from music_assistant.providers.musicbrainz.constants import MAGICISRC_URL
from music_assistant.providers.musicbrainz.provider import (
    relation_urls,
    release_links,
    release_matches_album,
)

from .album_tracks import AlbumListing, album_listing, album_track_backfills, mapped_album_listing
from .base import (
    AUTHORITATIVE_REFRESH,
    EXTERNAL_ID_LOOKUP_ERRORS,
    MAX_EXTERNAL_ID_MATCH_LOOKUPS,
    TEMPORARY_LOOKUP_ERRORS,
    LibraryItemSyncDetails,
    MediaControllerBase,
)

if TYPE_CHECKING:
    from collections.abc import Hashable, Iterable, Mapping, Sequence

    from music_assistant import MusicAssistant
    from music_assistant.providers.musicbrainz import MusicbrainzProvider
    from music_assistant.providers.musicbrainz.models import (
        MusicBrainzBarcodeRelease,
        MusicBrainzRecording,
        MusicBrainzRelease,
        MusicBrainzReleaseLinks,
        MusicBrainzTrack,
    )


# on top of the fetch failures, a MusicBrainz lookup tolerates an HTTP status error: unlike
# a music provider, MusicBrainz has no account whose failure must surface, and the evidence
# it supplies is optional
_MUSICBRAINZ_LOOKUP_ERRORS: Final[tuple[type[Exception], ...]] = (
    *PROVIDER_FETCH_ERRORS,
    aiohttp.ClientResponseError,
)
# what costs one provider its album listing without failing the album itself
_SKIPPED_ALBUM_LISTING_ERRORS: tuple[type[Exception], ...] = (
    MusicAssistantError,
    *PROVIDER_FETCH_ERRORS,
    aiohttp.ClientError,
)

# how many seconds the duration of one and the same track may differ between sources
_TRACK_DURATION_TOLERANCE = 8

# how many of a release group's official editions are looked up on the music providers,
# likeliest first: each one costs a MusicBrainz release lookup and a barcode fan-out
_MAX_EDITION_LOOKUPS = 3


@dataclass
class _BaseTracksMemo:
    """Single-slot memo holding the tracklist of one base album, resolved on first use."""

    resolved: bool = False
    tracks: list[Track] | None = None


# Bare-text search cutoff: library_items returns up to this many title-matches
# on page 1 before declining to top up with artist-only matches. library_count
# mirrors the cutoff so counts and lists track 1-1 — above the cutoff, only
# title-matching albums are visible, so the count must drop the artist union.
_SEARCH_ARTIST_PASS_CUTOFF = 25

# DR quality thresholds (mirrors src/helpers/album_tags.ts on the frontend).
_DR_BUCKET_RANGES: dict[str, tuple[float, float | None]] = {
    "excellent": (14, None),
    "good": (10, 14),
    "fair": (7, 10),
    "poor": (0, 7),
}

# Map a filter accolade-kind -> how it matches each string in the JSON accolades[]
# array (3.2.0+ merged shape). Derived from the ACCOLADE_KINDS vocabulary that
# *writes* those strings, so a renamed display name can't silently turn these
# filters into zero-row queries. Dated honors inline their date in the display
# string ("Album of the Year (2024)"), so they match by prefix on the bare award
# name — one kind covers every year/month variant; undated review-column kinds
# match exactly. "review" is excluded: it's the default column, not a filter.
# (mode, value): mode is "exact" or "prefix".
_ACCOLADE_KIND_MATCH: dict[str, tuple[str, str]] = {
    kind: ("prefix" if dated else "exact", display)
    for kind, (display, dated) in ACCOLADE_KINDS.items()
    if kind != "review"
}


# Table-valued scan of the album's critical-reception sources array; every CR
# filter clause and rating sort key below builds on this one fragment so a
# future schema move only needs a single edit.
_CR_SOURCES_EACH = "json_each(albums.metadata, '$.critical_reception.sources')"

# The canonical (measured) album dynamic range. Extracted for the same reason as
# _CR_SOURCES_EACH: it feeds the DR bucket filter, both dr sort keys, the summary
# query and the sync-details query, so a schema move stays a single edit.
_DR_JSON = "json_extract(albums.metadata, '$.dynamic_range')"

# The listen-later shelf is per-user: it lives in the album_listen_later association
# table, keyed on (item_id, userid), not on the `albums.listen_later` column that a
# fork database still carries. Every read below is bound to :listen_later_userid.
#
# The legacy columns are still on the albums row and still selected by `albums.*`, so
# the computed columns MUST come first in the SELECT list. With duplicate column names
# aiosqlite/sqlite3 Row resolves to the FIRST match, so an override appended after
# `albums.*` would be silently ignored and every read would fall back to the global
# bit. tests/core/test_album_listen_later_per_user.py pins that ordering.
_LISTEN_LATER_ADDED_AT_SQL = (
    f"(SELECT added_at FROM {DB_TABLE_ALBUM_LISTEN_LATER} "
    "WHERE item_id = albums.item_id AND userid = :listen_later_userid)"
)
_LISTEN_LATER_FLAG_SQL = (
    f"EXISTS(SELECT 1 FROM {DB_TABLE_ALBUM_LISTEN_LATER} "
    "WHERE item_id = albums.item_id AND userid = :listen_later_userid)"
)
# the membership test used by the `listen_later=` filter; phrased over albums.item_id
# so it composes with the other WHERE fragments without needing a JOIN
_LISTEN_LATER_MEMBER_SQL = (
    f"albums.item_id IN (SELECT item_id FROM {DB_TABLE_ALBUM_LISTEN_LATER} "
    "WHERE userid = :listen_later_userid)"
)


def _current_userid() -> str:
    """
    Return the calling user's id for a listen-later query, or "" when there is none.

    Fails closed on purpose. `userid` is NOT NULL and no account has an empty id, so ""
    matches no association row: a background task or an unauthenticated caller sees an
    empty shelf rather than the union of everyone's saves.
    """
    user = get_current_user()
    return user.user_id if user else ""


# Rating-bucket vocabulary per CR source: the selector values a client may send and
# the width of the bucket each selector spans. Both sources score in half points (AMG
# 0.5-5.0 stars, TPS 0.5-10), so a selector is one exact step: 4.5 covers [4.5, 5.0)
# and 4 covers [4.0, 4.5). An off-grid score (TPS 8.75, 9.2) lands in the step below it.
_CR_RATING_SPECS: dict[str, tuple[frozenset[float], float]] = {
    "AMG": (frozenset(n / 2 for n in range(1, 11)), 0.5),
    "TPS": (frozenset(n / 2 for n in range(1, 21)), 0.5),
}


def _cr_source_exists(source_sql: str, extra_sql: str = "") -> str:
    """
    EXISTS clause over the CR sources array, filtered to one source.

    :param source_sql: SQL fragment the source must equal (literal or bound param).
    :param extra_sql: Optional extra condition, including its leading `` AND ``.
    """
    return (
        f"EXISTS(SELECT 1 FROM {_CR_SOURCES_EACH} "
        f"WHERE json_extract(value, '$.source') = {source_sql}{extra_sql})"
    )


def _cr_rating_sort_key(source: str, direction: str) -> str:
    """ORDER BY fragment sorting on the given CR source's rating."""
    return (
        "(SELECT json_extract(value, '$.rating') "
        f"FROM {_CR_SOURCES_EACH} "
        f"WHERE json_extract(value, '$.source') = '{source}' LIMIT 1) {direction} NULLS LAST"
    )


def _like_prefix(value: str) -> str:
    """
    Escape LIKE wildcards in a literal, then append % for a prefix match.

    The clause that uses the result pairs it with ESCAPE so the doubled
    backslash escapes are honored against SQLite's % / _ wildcards.
    """
    escaped = value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"{escaped}%"


def _coerce_float_list(values: Iterable[Any] | None) -> list[float]:
    """
    Coerce a heterogeneous list to floats; drop entries that won't survive float().

    The api commands annotate these as ``list[float | int]``, and the int arm is not
    redundant: JSON has no float literal, so a client picking the 4-star bucket sends
    ``4``, and against a strict ``list[float]`` the api parser fails the union and
    silently drops the *whole* argument (turning the filter off) rather than widening
    the value. The JSON deserializer also preserves stray ``null`` / non-numeric
    entries; without this filter a malformed payload would raise out of the
    bucket-clause builders.

    The ``bool`` guard is not redundant: ``try_parse_float(True)`` returns 1.0.
    """
    return [
        f
        for v in (values or ())
        if not isinstance(v, bool) and (f := try_parse_float(v, None)) is not None
    ]


_FEAT_SUFFIX = re.compile(
    r"\s*[([]?\s*(?:feat\.?|ft\.?|featuring|with)\s+[^)\]]*[)\]]?\s*$", re.IGNORECASE
)
_RELEASE_SUFFIX = re.compile(
    r"\s*[([](?:bonus track|bonus|remaster(?:ed)?(?: \d{4})?|live|demo|instrumental"
    r"|[a-z ]*cover|[a-z ]*version|edit|radio edit)[^)\]]*[)\]]\s*$",
    re.IGNORECASE,
)
_LEADING_TRACK_NO = re.compile(r"^\s*\d{1,2}\s*[-_.]\s*")


def _track_name_variants(name: str) -> set[str]:
    """
    Return the spellings a provider may use for a track the library already holds.

    A streaming listing decorates a title in ways a local tag does not: a "(feat. X)"
    credit the tagger folded into the artist, a "(Bonus Track)" / "(2015 Remaster)"
    marker for the edition it sells, or -- on Bandcamp, which serves whatever the
    artist typed -- the "01-Artist-Title" filename itself. Compared on the raw title
    alone each of those reads as a track the library is missing.
    """
    variants = {name}
    for pattern in (_FEAT_SUFFIX, _RELEASE_SUFFIX, _LEADING_TRACK_NO):
        if stripped := pattern.sub("", name).strip():
            variants.add(stripped)
    # "01-Amestigon-Demiurg": a filename carrying its own artist field
    parts = name.split("-")
    if len(parts) >= 3 and parts[0].strip().isdigit() and (rest := "-".join(parts[2:]).strip()):
        variants.add(rest)
    return variants


def _names_same_track(provider_name: str, library_names: Iterable[str]) -> bool:
    """
    Return True if a provider track title names a track the library already holds.

    The exact lowercase compare this backs up matches only identical spellings, so a
    typographic apostrophe, an ellipsis character, a diacritic or "ft." against
    "feat." is enough to admit a second copy of a track that is already listed.
    """
    library_names = list(library_names)
    return any(
        _numbering(variant) == _numbering(library_name)
        and (
            compare_strings(variant, library_name, strict=True)
            or loose_compare_strings(variant, library_name)
            or compare_strings(variant, library_name, strict=False)
        )
        for variant in _track_name_variants(provider_name)
        for library_name in library_names
    )


# roman numerals only in capitals, or words like "mix" and "dim" would count as numbers
_NUMBERING = re.compile(
    r"\b(\d+|(?=[IVXLCDM]+\b)M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3}))\b"
)


def _numbering(name: str) -> list[str]:
    """
    Return the numbers (arabic or roman) a track title carries, in order.

    "Song 1" and "Song 2" are a fuzzy match yet two tracks, as are "Part I" and "Part II",
    so two titles only name the same track when their numbering agrees.
    """
    return [match for match in _NUMBERING.findall(name) if match]


def _drop_renamed_copies(assembled: AlbumListing, library: list[Track]) -> AlbumListing:
    """
    Drop the provider entries that only respell a track the library already holds.

    The entry's listing then counts for that library row, when its name names only one.

    :param assembled: The album as upstream's listing assembles it.
    :param library: The album's library rows.
    """
    library_names = [row.name for row in library]
    tracks: list[Track] = []
    for track in assembled.tracks:
        if track.provider == "library" or not _names_same_track(track.name, library_names):
            tracks.append(track)
            continue
        # a typographic apostrophe, a "(feat. X)" credit or a Bandcamp "01-Artist-Title"
        # filename of a track the library holds
        rows = [row for row in library if _names_same_track(track.name, [row.name])]
        for listed in assembled.listed_ids.values():
            item_id = listed.pop(str(track.uri), None)
            if item_id is not None and len(rows) == 1:
                listed.setdefault(str(rows[0].uri), item_id)
    return replace(assembled, tracks=tracks)


# share of a listing's running time the library must hold for the listing to add nothing
_SPLIT_COVERAGE = 0.95


def _drop_finer_splits(
    assembled: AlbumListing,
    library: list[Track],
    listings: Sequence[tuple[str, Sequence[Track]]],
) -> AlbumListing:
    """
    Drop the provider entries of a listing that only splits the library's audio finer.

    A one-track CD edition and its seven-part digital release are the same 40 minutes;
    merged by position, the parts past the first read as tracks the library lacks.

    :param assembled: The album as the listing assembles it.
    :param library: The album's library rows.
    :param listings: The album's tracklists, each with the provider instance that served it.
    """
    held = [row.duration for row in library]
    if not held or not all(held):
        return assembled
    split_uris: set[str] = set()
    for _, tracks in listings:
        if len(tracks) <= len(library) or not all(track.duration for track in tracks):
            continue
        ordered = sorted(tracks, key=lambda track: (track.disc_number or 1, track.track_number))
        paired = sum(track.duration for track in ordered[: len(library)])
        extra = sum(track.duration for track in ordered[len(library) :])
        # the held audio left over once the listing's first tracks are paired off must
        # account for the rest, or the rest is content (a bonus track) the library lacks
        if sum(held) - paired >= _SPLIT_COVERAGE * extra:
            split_uris.update(str(track.uri) for track in tracks if track.provider != "library")
    if not split_uris:
        return assembled
    kept = [
        track
        for track in assembled.tracks
        if track.provider == "library" or str(track.uri) not in split_uris
    ]
    for listed in assembled.listed_ids.values():
        for uri in split_uris:
            listed.pop(uri, None)
    return replace(assembled, tracks=kept)


def _rating_bucket_clause(
    source: str, values: Iterable[float], param_prefix: str
) -> tuple[str, dict[str, Any]]:
    """
    Build the WHERE fragment for the given source's rating buckets.

    Selectors outside the source's vocabulary (see ``_CR_RATING_SPECS``) are dropped;
    each surviving selector N matches the half-open range [N, N + width) — one exact
    half-point step.
    """
    allowed, width = _CR_RATING_SPECS[source]
    valid = sorted({v for v in _coerce_float_list(values) if v in allowed})
    if not valid:
        return "", {}
    bucket_clauses: list[str] = []
    params: dict[str, Any] = {}
    for i, lo in enumerate(valid):
        lo_key, hi_key = f"{param_prefix}_lo_{i}", f"{param_prefix}_hi_{i}"
        params[lo_key] = lo
        params[hi_key] = lo + width
        bucket_clauses.append(
            f"(json_extract(value, '$.rating') >= :{lo_key} "
            f"AND json_extract(value, '$.rating') < :{hi_key})"
        )
    inner = " OR ".join(bucket_clauses)
    sub = _cr_source_exists(f"'{source}'", f" AND ({inner})")
    return sub, params


def _source_favorite_clause(source: str, param_prefix: str) -> tuple[str, dict[str, Any]]:
    """Match albums where the given source has favorite=true."""
    src_key = f"{param_prefix}_src"
    sub = _cr_source_exists(f":{src_key}", " AND json_extract(value, '$.favorite') = 1")
    return sub, {src_key: source}


def _source_accolades_clause(
    source: str, kinds: list[str], param_prefix: str
) -> tuple[str, dict[str, Any]]:
    """
    Match albums where the given source carries one of the requested accolade kinds.

    Each kind resolves (via ``_ACCOLADE_KIND_MATCH``) to either an exact match on a
    review-column accolade (``TYMHM``) or a LIKE-prefix match on a dated award accolade
    (``Album of the Year (2024)`` — the date is inlined, so the bare award name as a
    prefix covers every year/month variant). Both are matched against the source's
    merged ``accolades[]`` array. Unknown kinds are ignored.
    """
    src_key = f"{param_prefix}_src"
    params: dict[str, Any] = {src_key: source}
    conditions: list[str] = []
    for i, kind in enumerate(kinds):
        match = _ACCOLADE_KIND_MATCH.get(kind)
        if match is None:
            continue
        mode, value = match
        key = f"{param_prefix}_{i}"
        if mode == "prefix":
            params[key] = _like_prefix(value)
            conditions.append(f"accolade_each.value LIKE :{key} ESCAPE '\\'")
        else:
            params[key] = value
            conditions.append(f"accolade_each.value = :{key}")
    if not conditions:
        return "", {}
    cond_or = " OR ".join(conditions)
    sub = (
        f"EXISTS(SELECT 1 FROM {_CR_SOURCES_EACH} src "
        f"WHERE json_extract(src.value, '$.source') = :{src_key} "
        "AND EXISTS(SELECT 1 FROM "
        "json_each(json_extract(src.value, '$.accolades')) accolade_each "
        f"WHERE {cond_or}))"
    )
    return sub, params


def _source_untagged_clause(source: str, param_prefix: str) -> tuple[str, dict[str, Any]]:
    """Match albums that do not carry an entry for the given source."""
    src_key = f"{param_prefix}_src"
    sub = (
        f"NOT EXISTS(SELECT 1 FROM {_CR_SOURCES_EACH} "
        f"WHERE json_extract(value, '$.source') = :{src_key})"
    )
    return sub, {src_key: source}


def _apply_critical_reception_filters(  # noqa: PLR0913
    *,
    query_parts: list[str],
    query_params: dict[str, Any],
    dr_buckets: list[str] | None,
    amg_ratings: list[float | int] | None,
    amg_favorite: bool | None,
    amg_accolades: list[str] | None,
    amg_untagged: bool | None,
    tps_ratings: list[float | int] | None,
    tps_favorite: bool | None,
    tps_accolades: list[str] | None,
    tps_untagged: bool | None,
    match_mode: str = "all",
) -> None:
    """
    Append SQL clauses for critical_reception filters into the supplied lists.

    Each list-shaped filter OR-combines its values internally (a DR bucket selector
    matches if the album falls in any of the chosen buckets). The ``match_mode``
    parameter controls how the resulting top-level clauses combine with each other:

    - ``"all"`` (default): clauses are appended individually to ``query_parts`` so
      they AND with each other and with the rest of the surrounding query.
    - ``"any"``: clauses are collected locally and appended as one OR group so an
      album matches if it satisfies *any* active critical-reception filter, while
      the OR group itself still ANDs with non-reception filters (favorite, genre,
      provider, etc.). Falls back to "all" semantics when zero or one clause is
      active, since OR over a single clause is identical to AND.

    :param match_mode: ``"all"`` or ``"any"``; any other value is treated as ``"all"``.
    """
    # Collect clauses locally; we'll decide how to splice them into query_parts
    # based on match_mode at the end.
    local_parts: list[str] = []

    # DR buckets — combine into a single OR clause referencing one extracted value.
    # Prefers the canonical (measured) `$.dynamic_range` and falls back to the
    # AMG-review-reported `$.critical_reception.amg_dr` so an album with only the
    # review value still buckets the same way the on-cover badge displays it (the
    # badge does the same fallback in useAlbumTags / parseAlbumTags on the
    # frontend). `untagged` matches albums where both values are null.
    if dr_buckets:
        kinds = [b for b in dr_buckets if b in _DR_BUCKET_RANGES or b == "untagged"]
        if kinds:
            dr_path = (
                "COALESCE("
                f"{_DR_JSON}, "
                "json_extract(albums.metadata, '$.critical_reception.amg_dr')"
                ")"
            )
            or_parts: list[str] = []
            for i, kind in enumerate(kinds):
                if kind == "untagged":
                    or_parts.append(f"{dr_path} IS NULL")
                    continue
                lo, hi = _DR_BUCKET_RANGES[kind]
                lo_key, hi_key = f"dr_{kind}_lo_{i}", f"dr_{kind}_hi_{i}"
                query_params[lo_key] = lo
                if hi is None:
                    or_parts.append(f"{dr_path} >= :{lo_key}")
                else:
                    query_params[hi_key] = hi
                    or_parts.append(f"({dr_path} >= :{lo_key} AND {dr_path} < :{hi_key})")
            local_parts.append("(" + " OR ".join(or_parts) + ")")

    # Per-source review filters: rating buckets, the favorite flag, accolade-kind
    # filters (merged review-column types + award labels) and the untagged flag.
    # Both sources take the identical shape, so drive them from one tuple instead
    # of keeping a literal AMG/TPS twin of every block.
    for source, ratings, favorite, accolades_list, untagged, prefix in (
        ("AMG", amg_ratings, amg_favorite, amg_accolades, amg_untagged, "amg"),
        ("TPS", tps_ratings, tps_favorite, tps_accolades, tps_untagged, "tps"),
    ):
        if ratings:
            clause, params = _rating_bucket_clause(source, list(ratings), f"{prefix}_rb")
            if clause:
                local_parts.append(clause)
                query_params.update(params)
        if favorite:
            clause, params = _source_favorite_clause(source, f"{prefix}_fav")
            local_parts.append(clause)
            query_params.update(params)
        if accolades_list:
            clause, params = _source_accolades_clause(source, list(accolades_list), f"{prefix}_acc")
            if clause:
                local_parts.append(clause)
                query_params.update(params)
        if untagged:
            clause, params = _source_untagged_clause(source, f"{prefix}_unt")
            local_parts.append(clause)
            query_params.update(params)

    if not local_parts:
        return
    if match_mode == "any" and len(local_parts) > 1:
        # Single OR group ANDed against everything else in query_parts. Parenthesize
        # to keep the precedence intact when the caller joins with " AND ".
        query_parts.append("(" + " OR ".join(local_parts) + ")")
    else:
        query_parts.extend(local_parts)


def _apply_album_specific_filters(  # noqa: PLR0913
    *,
    query_parts: list[str],
    query_params: dict[str, Any],
    album_types: list[AlbumType] | None,
    listen_later: bool | None,
    dr_buckets: list[str] | None,
    amg_ratings: list[float | int] | None,
    amg_favorite: bool | None,
    amg_accolades: list[str] | None,
    amg_untagged: bool | None,
    tps_ratings: list[float | int] | None,
    tps_favorite: bool | None,
    tps_accolades: list[str] | None,
    tps_untagged: bool | None,
    match_mode: str,
) -> None:
    """
    Append the album-specific (album_type / listen_later / critical-reception) clauses.

    Shared by :meth:`AlbumsController.library_items` and
    :meth:`AlbumsController.library_count` so the listed rows and the displayed count
    apply identical album filters; only the search clause is handled per-method.
    """
    if album_types:
        query_parts.append("albums.album_type IN :album_types")
        query_params["album_types"] = [x.value for x in album_types]
    if listen_later is not None:
        # Scoped to the calling user: the shelf is per-user, so an unscoped query would
        # show everyone in the household everyone else's saves. `NOT (...)` rather than
        # a negated subquery so an album nobody saved still matches listen_later=False.
        query_parts.append(
            _LISTEN_LATER_MEMBER_SQL if listen_later else f"NOT ({_LISTEN_LATER_MEMBER_SQL})"
        )
        query_params["listen_later_userid"] = _current_userid()
    _apply_critical_reception_filters(
        query_parts=query_parts,
        query_params=query_params,
        dr_buckets=dr_buckets,
        amg_ratings=amg_ratings,
        amg_favorite=amg_favorite,
        amg_accolades=amg_accolades,
        amg_untagged=amg_untagged,
        tps_ratings=tps_ratings,
        tps_favorite=tps_favorite,
        tps_accolades=tps_accolades,
        tps_untagged=tps_untagged,
        match_mode=match_mode,
    )


@dataclass(slots=True)
class AlbumSyncDetails(LibraryItemSyncDetails):
    """
    Lightweight sync snapshot of a library album.

    Carries the enhanced-branch fields the provider sync loop needs to decide whether
    to refresh review data or demote a listen-later row, so it can do both without
    hydrating a full Album (which is what upstream's lightweight snapshot avoids).
    """

    listen_later: bool = False
    critical_reception: CriticalReception | None = None
    dynamic_range: float | None = None


class AlbumsController(MediaControllerBase[Album]):
    """Controller managing MediaItems of type Album."""

    db_table = DB_TABLE_ALBUMS
    media_type = MediaType.ALBUM
    item_cls = Album
    summary_item_cls = AlbumSummary
    # Sort keys that reference columns/JSON paths unique to the albums table.
    # `NULLS LAST` keeps unsaved listen-later rows out of the way; the dr/amg/tps
    # sorts target `albums.metadata` JSON fields that only exist on this table.
    extra_sort_keys: Mapping[str, str] = MappingProxyType(
        {
            # the *association's* timestamp, not albums.listen_later_added_at: that
            # column is the retired household-wide stamp, so sorting on it would order
            # one user's shelf by when somebody else saved the album.
            "listen_later_added_at": f"{_LISTEN_LATER_ADDED_AT_SQL} ASC NULLS LAST",
            "listen_later_added_at_desc": f"{_LISTEN_LATER_ADDED_AT_SQL} DESC NULLS LAST",
            # `dr` sorts on the canonical (measured) album dynamic range — not the
            # AMG-review-reported value, which lives at $.critical_reception.amg_dr.
            # NULLS LAST so albums without a measured DR don't float to the top of
            # an ASC sort (a long tail of un-analyzed albums would otherwise hide
            # the entries the user actually wants to see).
            "dr": f"{_DR_JSON} ASC NULLS LAST",
            "dr_desc": f"{_DR_JSON} DESC NULLS LAST",
            "amg_rating": _cr_rating_sort_key("AMG", "ASC"),
            "amg_rating_desc": _cr_rating_sort_key("AMG", "DESC"),
            "tps_rating": _cr_rating_sort_key("TPS", "ASC"),
            "tps_rating_desc": _cr_rating_sort_key("TPS", "DESC"),
        }
    )
    not_available_translation_key = "album_not_available_on_music_services"
    artist_link = (DB_TABLE_ALBUM_ARTISTS, "album_id")
    # an album found by a MusicBrainz id is kept under it, for later lookups and discographies
    stored_external_id_types = frozenset({ExternalID.MB_RELEASEGROUP, ExternalID.MB_ALBUM})

    def __init__(self, mass: MusicAssistant) -> None:
        """Initialize class."""
        super().__init__(mass)
        # the hints already logged, so each is logged once
        self._logged_hints: set[Hashable] = set()
        # register (extra) api handlers
        api_base = self.api_base
        self.mass.register_api_command(
            f"music/{api_base}/letter_index",
            self.letter_index,
            required_scope=Scope.LIBRARY_READ,
            allow_impersonation=True,
        )
        self.mass.register_api_command(
            f"music/{api_base}/album_tracks",
            self.tracks,
            required_scope=Scope.LIBRARY_READ,
            allow_impersonation=True,
        )
        self.mass.register_api_command(
            f"music/{api_base}/album_versions", self.versions, required_scope=Scope.LIBRARY_READ
        )

    @property
    def base_query(self) -> tuple[str, dict[str, Any]]:
        """Return the base SELECT query for albums and its bound query params."""
        query = f"""
        SELECT
            {_LISTEN_LATER_FLAG_SQL} AS listen_later,
            {_LISTEN_LATER_ADDED_AT_SQL} AS listen_later_added_at,
            albums.*,
            {self._external_ids_query()} AS external_ids,
            {self._favorite_query()} AS favorite,
            {self._provider_mappings_query()} AS provider_mappings,
            (SELECT JSON_GROUP_ARRAY(
                json_object(
                'item_id', artists.item_id,
                'provider', 'library',
                    'name', artists.name,
                    'sort_name', artists.sort_name,
                    'media_type', 'artist'
                )) FROM artists JOIN album_artists on album_artists.album_id = albums.item_id  WHERE artists.item_id = album_artists.artist_id) AS artists
            FROM albums"""
        return query, {"listen_later_userid": _current_userid()}

    @property
    def summary_query(self) -> tuple[str, dict[str, Any]]:
        """Return the slim SELECT query used for album summary listings."""
        artists_query = self._artist_mappings_summary_query(DB_TABLE_ALBUM_ARTISTS, "album_id")
        query = f"""
        SELECT
            {self._summary_base_columns()},
            albums.version,
            albums.year,
            albums.album_type,
            {_LISTEN_LATER_FLAG_SQL} AS listen_later,
            {_LISTEN_LATER_ADDED_AT_SQL} AS listen_later_added_at,
            json_extract(albums.metadata, '$.critical_reception') AS critical_reception,
            {_DR_JSON} AS dynamic_range,
            {self._provider_mappings_query()} AS provider_mappings,
            {artists_query} AS artists
            FROM albums"""
        return query, {"listen_later_userid": _current_userid()}

    async def get(
        self,
        item_id: str,
        provider_instance_id_or_domain: str,
        allow_update_metadata: bool = True,
        recursive: bool = True,
    ) -> Album:
        """Return (full) details for a single media item."""
        album = await super().get(
            item_id,
            provider_instance_id_or_domain,
            allow_update_metadata=allow_update_metadata,
        )
        if not recursive:
            return album

        # append artist details to full album item (resolve ItemMappings)
        album_artists: UniqueList[Artist | ItemMapping] = UniqueList()
        for artist in album.artists:
            if not isinstance(artist, ItemMapping):
                album_artists.append(artist)
                continue
            with contextlib.suppress(MediaNotFoundError):
                album_artists.append(
                    await self.mass.music.artists.get(
                        artist.item_id, artist.provider, allow_update_metadata=False
                    )
                )
        album.artists = album_artists
        return album

    async def library_items(  # noqa: PLR0913
        self,
        favorite: bool | None = None,
        search: str | None = None,
        limit: int = 500,
        offset: int = 0,
        order_by: str | None = None,
        provider: str | list[str] | None = None,
        genre: int | list[int] | None = None,
        played_only: bool = False,
        album_types: list[AlbumType] | None = None,
        listen_later: bool | None = None,
        dr_buckets: list[str] | None = None,
        amg_ratings: list[float | int] | None = None,
        amg_favorite: bool | None = None,
        amg_accolades: list[str] | None = None,
        amg_untagged: bool | None = None,
        tps_ratings: list[float | int] | None = None,
        tps_favorite: bool | None = None,
        tps_accolades: list[str] | None = None,
        tps_untagged: bool | None = None,
        critical_reception_match: str = "all",
        *,
        sort_field: SortField | None = None,
        sort_direction: SortDirection | None = None,
        summary: bool = True,
        reachable_via: list[str] | None = None,
        random_seed: int | None = None,
        **kwargs: Any,
    ) -> list[Album]:
        """
        Get in-database albums.

        :param favorite: Only include the current user's likes (True) or dislikes (False).
        :param search: Filter by search query.
        :param limit: Maximum number of items to return.
        :param offset: Number of items to skip.
        :param random_seed: Keep random ordering stable across pages with the same seed.
        :param order_by: DEPRECATED - use sort_field and sort_direction instead.
        :param provider: Filter by provider instance ID (single string or list).
        :param genre: Filter by genre id(s).
        :param played_only: Filter to only played albums.
        :param album_types: Filter by album types.
        :param sort_field: Sort field to use.
        :param sort_direction: Sort direction, the field's default when omitted.
        :param summary: When True (default), return slim summary items containing only the
            fields needed for a list view. Set to False to get fully hydrated items.
        :param dr_buckets: Filter by DR quality bucket (excellent/good/fair/poor/untagged).
        :param amg_ratings / tps_ratings: Filter by review-source rating buckets
            (half points, AMG 0.5..5.0 / TPS 0.5..10, each selector one exact step).
        :param amg_favorite / tps_favorite: Keep only entries flagged as favourite.
        :param amg_accolades / tps_accolades: Filter by accolade kind (aoty,
            record_of_the_month, honorable_mention, score_revised, tymhm, sitf,
            ymio, lit, rfu).
        :param amg_untagged / tps_untagged: Keep only albums missing that source.
        :param critical_reception_match: ``"all"`` (default) ANDs all DR/AMG/TPS clauses;
            ``"any"`` ORs them so an album matches if it satisfies at least one.
        :param reachable_via: Restrict results to items with a provider mapping reachable
            through one of these provider instance ids (OR semantics). See
            `MediaControllerBase.library_items` for the full semantics.
        """
        extra_sort_sql = self.extra_sort_sql(sort_field, order_by)
        field, direction = (
            (None, None)
            if extra_sort_sql
            else self.resolve_sort(sort_field, sort_direction, order_by)
        )
        reachable_via = self._resolve_reachable_via(reachable_via)
        if reachable_via is not None and not reachable_via:
            return []
        extra_query_params: dict[str, Any] = {}
        # album-specific filters (album_type / listen_later / critical_reception),
        # shared with library_count and letter_index so all three stay in sync.
        extra_query_parts = self._library_filter_parts(
            extra_query_params,
            album_types,
            listen_later=listen_later,
            dr_buckets=dr_buckets,
            amg_ratings=amg_ratings,
            amg_favorite=amg_favorite,
            amg_accolades=amg_accolades,
            amg_untagged=amg_untagged,
            tps_ratings=tps_ratings,
            tps_favorite=tps_favorite,
            tps_accolades=tps_accolades,
            tps_untagged=tps_untagged,
            match_mode=critical_reception_match,
        )
        extra_join_parts: list[str] = []
        artist_table_joined = False
        if field == SortField.ARTIST_NAME:
            extra_join_parts.append(
                "JOIN album_artists ON album_artists.album_id = albums.item_id "
                "JOIN artists ON artists.item_id = album_artists.artist_id"
            )
            artist_table_joined = True
        if search and " - " in search:
            # handle combined artist + title search
            artist_str, title_str = search.split(" - ", 1)
            search = None
            title_str = create_safe_string(title_str, True, True)
            artist_str = create_safe_string(artist_str, True, True)
            extra_query_parts.append(
                search_name_match_clause("albums", title_str, "search_title", extra_query_params)
            )
            if not artist_table_joined:
                extra_join_parts.append(
                    "JOIN album_artists ON album_artists.album_id = albums.item_id "
                    "JOIN artists ON artists.item_id = album_artists.artist_id "
                    "AND "
                    + search_name_match_clause(
                        "artists", artist_str, "search_artist", extra_query_params
                    )
                )
                artist_table_joined = True
            else:
                extra_query_parts.append(
                    search_name_match_clause(
                        "artists", artist_str, "search_artist", extra_query_params
                    )
                )
        result = await self.get_library_items_by_query(
            favorite=favorite,
            search=search,
            genre_ids=genre,
            limit=limit,
            offset=offset,
            sort_field=field,
            sort_direction=direction,
            extra_sort_sql=extra_sort_sql,
            provider_filter=self._provider_filter_considering_reachability(provider, reachable_via),
            extra_query_parts=extra_query_parts,
            extra_query_params=extra_query_params,
            extra_join_parts=extra_join_parts,
            played_only=played_only,
            # listen-later items intentionally don't flip in_library, so they'd
            # be filtered out by the standard library JOIN. Relax the filter
            # when this query is scoped to the listen-later list.
            in_library_only=listen_later is not True,
            summary=summary,
            reachable_via=reachable_via,
            random_seed=random_seed,
        )

        # Calculate how many more items we need to reach the original limit
        remaining_limit = limit - len(result)

        if (
            search
            and len(result) < _SEARCH_ARTIST_PASS_CUTOFF
            and not offset
            and remaining_limit > 0
        ):
            # append artist items to result
            search = create_safe_string(search, True, True)
            if not artist_table_joined:
                extra_join_parts.append(
                    "JOIN album_artists ON album_artists.album_id = albums.item_id "
                    "JOIN artists ON artists.item_id = album_artists.artist_id "
                    "AND "
                    + search_name_match_clause(
                        "artists", search, "search_artist", extra_query_params
                    )
                )
            else:
                extra_query_parts.append(
                    search_name_match_clause("artists", search, "search_artist", extra_query_params)
                )
            existing_uris = {item.uri for item in result}

            for album in await self.get_library_items_by_query(
                favorite=favorite,
                search=None,
                genre_ids=genre,
                limit=remaining_limit,
                sort_field=field,
                sort_direction=direction,
                extra_sort_sql=extra_sort_sql,
                provider_filter=self._provider_filter_considering_reachability(
                    provider, reachable_via
                ),
                extra_query_parts=extra_query_parts,
                extra_query_params=extra_query_params,
                extra_join_parts=extra_join_parts,
                in_library_only=listen_later is not True,
                summary=summary,
                reachable_via=reachable_via,
                random_seed=random_seed,
            ):
                # prevent duplicates (when artist is also in the title)
                if album.uri not in existing_uris:
                    result.append(album)
                    # Stop if we've reached the original limit
                    if len(result) >= limit:
                        break
        return result

    async def letter_index(  # noqa: PLR0913
        self,
        favorite: bool | None = None,
        search: str | None = None,
        provider: str | list[str] | None = None,
        genre: int | list[int] | None = None,
        played_only: bool = False,
        album_types: list[AlbumType] | None = None,
        listen_later: bool | None = None,
        dr_buckets: list[str] | None = None,
        amg_ratings: list[float | int] | None = None,
        amg_favorite: bool | None = None,
        amg_accolades: list[str] | None = None,
        amg_untagged: bool | None = None,
        tps_ratings: list[float | int] | None = None,
        tps_favorite: bool | None = None,
        tps_accolades: list[str] | None = None,
        tps_untagged: bool | None = None,
        critical_reception_match: str = "all",
        *,
        sort_field: SortField | None = None,
        sort_direction: SortDirection | None = None,
        reachable_via: list[str] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, str | int]]:
        """
        Return where each starting letter begins in the in-database albums listing.

        Each entry holds a letter ("A" to "Z", or "#" for anything else) and the offset of
        its first album in ``library_items`` for the same arguments, in listing order.
        Empty when sorted on anything but name or sort name, or when searching.

        :param favorite: Only include the current user's likes (True) or dislikes (False).
        :param search: Filter by search query.
        :param provider: Filter by provider instance ID (single string or list).
        :param genre: Filter by genre id(s).
        :param played_only: Filter to only played albums.
        :param album_types: Filter by album types.
        :param sort_field: Sort field to use.
        :param sort_direction: Sort direction, the field's default when omitted.
        :param reachable_via: Restrict results to items with a provider mapping reachable
            through one of these provider instance ids, see `library_items`.

        Fork filters (listen_later, DR / AMG / TPS) mirror :meth:`library_items`, so the
        offsets match the filtered list. The listen-later view drops the in-library join,
        which the shared letter index can't, so it gets no index.
        """
        if listen_later is True:
            return []
        query_params: dict[str, Any] = {}
        return await self._library_letter_index(
            self._library_filter_parts(
                query_params,
                album_types,
                listen_later=listen_later,
                dr_buckets=dr_buckets,
                amg_ratings=amg_ratings,
                amg_favorite=amg_favorite,
                amg_accolades=amg_accolades,
                amg_untagged=amg_untagged,
                tps_ratings=tps_ratings,
                tps_favorite=tps_favorite,
                tps_accolades=tps_accolades,
                tps_untagged=tps_untagged,
                match_mode=critical_reception_match,
            ),
            query_params,
            favorite=favorite,
            search=search,
            provider=provider,
            genre=genre,
            played_only=played_only,
            sort_field=sort_field,
            sort_direction=sort_direction,
            reachable_via=reachable_via,
        )

    async def library_count(  # noqa: PLR0913
        self,
        favorite: bool | None = None,
        search: str | None = None,
        provider: str | list[str] | None = None,
        genre: int | list[int] | None = None,
        played_only: bool = False,
        album_types: list[AlbumType] | None = None,
        listen_later: bool | None = None,
        dr_buckets: list[str] | None = None,
        amg_ratings: list[float | int] | None = None,
        amg_favorite: bool | None = None,
        amg_accolades: list[str] | None = None,
        amg_untagged: bool | None = None,
        tps_ratings: list[float | int] | None = None,
        tps_favorite: bool | None = None,
        tps_accolades: list[str] | None = None,
        tps_untagged: bool | None = None,
        critical_reception_match: str = "all",
        # Caller's effective page-size hint. library_items's artist top-up only
        # fires on page 1 when page 1 has < cutoff hits AND remaining_limit > 0.
        # When the caller is paging at < cutoff items per page, the artist-only
        # delta is never visible — gating the union below on min(cutoff, limit)
        # keeps count parity with what the user actually sees.
        limit: int | None = None,
        # Accept the legacy `*_only` names so older clients keep working without
        # an immediate API contract bump. These are normalized into the boolean
        # filters below; new callers should use `favorite=` / `listen_later=`.
        favorite_only: bool = False,
        listen_later_only: bool = False,
        **kwargs: Any,
    ) -> int:
        """
        Return the total number of items in the library matching the filters.

        Filter args mirror :meth:`library_items` so count and list track each
        other 1-1 on any filtered view.
        """
        if favorite_only and favorite is None:
            favorite = True
        if listen_later_only and listen_later is None:
            listen_later = True
        # Build the non-search filter set once so we can apply it identically
        # to whichever search clause(s) the count requires below.
        base_params: dict[str, Any] = {}
        base_parts: list[str] = []
        base_joins: list[str] = []
        # in_library JOIN matches library_items: listen-later entries intentionally
        # don't flip in_library, so the JOIN is dropped when the caller is asking
        # for the listen-later subset.
        in_library_only = listen_later is not True
        self._apply_filters(
            query_parts=base_parts,
            query_params=base_params,
            favorite=favorite,
            search=None,
            genre_ids=self._preprocess_genre_ids(genre),
            provider_filter=self._ensure_provider_filter(provider),
            played_only=played_only,
            in_library_only=in_library_only,
        )
        _apply_album_specific_filters(
            query_parts=base_parts,
            query_params=base_params,
            album_types=album_types,
            listen_later=listen_later,
            dr_buckets=dr_buckets,
            amg_ratings=amg_ratings,
            amg_favorite=amg_favorite,
            amg_accolades=amg_accolades,
            amg_untagged=amg_untagged,
            tps_ratings=tps_ratings,
            tps_favorite=tps_favorite,
            tps_accolades=tps_accolades,
            tps_untagged=tps_untagged,
            match_mode=critical_reception_match,
        )

        async def _count(
            *,
            extra_parts: list[str] | None = None,
            extra_params_extra: dict[str, Any] | None = None,
            extra_joins: list[str] | None = None,
        ) -> int:
            parts = base_parts + (extra_parts or [])
            params = {**base_params, **(extra_params_extra or {})}
            joins = base_joins + (extra_joins or [])
            return await self._execute_count(parts, params, joins)

        # No search → single count with the base filters.
        if not search:
            return await _count()

        # "Artist - Album" mode: library_items splits on " - " and AND-joins title
        # against the album_artists table. There's no artist-pass fallback in this
        # branch, so the count is just the JOIN-filtered total.
        if " - " in search:
            artist_str, title_str = search.split(" - ", 1)
            title_safe = create_safe_string(title_str, True, True)
            artist_safe = create_safe_string(artist_str, True, True)
            # Reuse the shared matcher rather than hand-rolling LIKE: it picks the
            # FTS5 index or a LIKE scan depending on term length, and library_items
            # builds its clauses the same way — spelling it out here would desync
            # the count from the list the moment that helper changes.
            search_params: dict[str, Any] = {}
            title_clause = search_name_match_clause(
                "albums", title_safe, "search_title", search_params
            )
            artist_clause = search_name_match_clause(
                "artists", artist_safe, "search_artist", search_params
            )
            return await _count(
                extra_parts=[title_clause],
                extra_params_extra=search_params,
                extra_joins=[
                    "JOIN album_artists ON album_artists.album_id = albums.item_id "
                    "JOIN artists ON artists.item_id = album_artists.artist_id "
                    f"AND {artist_clause}"
                ],
            )

        # Bare-text mode: library_items pages return title-matches first, then
        # — only when the title-match result on page 1 fell under the cutoff —
        # top up with artist-only matches. So:
        #   • title_count >= cutoff → only title rows are ever visible.
        #     Counting the OR-union here would inflate by the artist-only delta.
        #   • title_count <  cutoff → page 1 includes the artist-only delta.
        #     |title ∪ artist| == |title| + |artist \ title|, which is exactly  # noqa: RUF003
        #     what the user sees, so the union count is right.
        search_safe = create_safe_string(search, True, True)
        bare_params: dict[str, Any] = {}
        title_clause = search_name_match_clause("albums", search_safe, "search", bare_params)
        title_count = await _count(
            extra_parts=[title_clause],
            extra_params_extra=bare_params,
        )
        # `limit` mirrors library_items' remaining_limit: the artist top-up never
        # fires once page 1 is already full of title hits, so a caller paging at
        # limit < cutoff never sees artist-only matches. Cap the cutoff to limit
        # so the count agrees with what the user actually scrolls through.
        effective_cutoff = (
            min(_SEARCH_ARTIST_PASS_CUTOFF, limit) if limit else _SEARCH_ARTIST_PASS_CUTOFF
        )
        if title_count >= effective_cutoff:
            return title_count
        union_params: dict[str, Any] = dict(bare_params)
        artist_clause = search_name_match_clause(
            "artists", search_safe, "search_artist", union_params
        )
        return await _count(
            extra_parts=[
                f"({title_clause} "
                "OR EXISTS(SELECT 1 FROM album_artists "
                "JOIN artists ON artists.item_id = album_artists.artist_id "
                "WHERE album_artists.album_id = albums.item_id "
                f"AND {artist_clause}))"
            ],
            extra_params_extra=union_params,
        )

    async def remove_item_from_library(self, item_id: str | int, recursive: bool = True) -> None:
        """Delete item from the library(database)."""
        db_id = int(item_id)  # ensure integer
        # recursively also remove album tracks
        for db_track in await self.get_library_album_tracks(db_id):
            if not recursive:
                raise MusicAssistantError("Album still has tracks linked")
            if await self.mass.music.database.get_count_from_query(
                f"SELECT 1 FROM {DB_TABLE_ALBUM_TRACKS} "
                "WHERE track_id = :track_id AND album_id != :album_id",
                {"track_id": int(db_track.item_id), "album_id": db_id},
            ):
                # one recording on two albums: the other album keeps the track
                continue
            with contextlib.suppress(MediaNotFoundError):
                await self.mass.music.tracks.remove_item_from_library(db_track.item_id)
        # remove the item before its relations so failed analysis cleanup leaves it intact
        await super().remove_item_from_library(item_id)
        # delete entry(s) from albumtracks table
        await self.mass.music.database.delete(DB_TABLE_ALBUM_TRACKS, {"album_id": db_id})
        # delete entry(s) from album artists table
        await self.mass.music.database.delete(DB_TABLE_ALBUM_ARTISTS, {"album_id": db_id})
        # delete this album from every user's listen-later shelf
        await self.mass.music.database.delete(DB_TABLE_ALBUM_LISTEN_LATER, {"item_id": db_id})

    async def set_listen_later(
        self, item_id: str | int, listen_later: bool, userid: str | None = None
    ) -> None:
        """
        Set the listen_later flag on a library album, for one user.

        Independent of `favorite` — this is the Roon-style "save for later" pile,
        not a library/favorites add. Stamps `added_at` with the current epoch on
        flip-to-true so the dedicated view can sort newest-first.

        The shelf is per-user: this writes a row in the album_listen_later
        association table, not the (retired) `albums.listen_later` column.

        :param item_id: Library album item_id (database id).
        :param listen_later: Whether the album should be on the user's shelf.
        :param userid: Whose shelf to write. Defaults to the calling user. It is a
            parameter rather than always-ambient so a caller with no request context
            (a maintenance script replaying the retired household shelf, a test) can be
            explicit; an ambient-only lookup would make those callers impossible to
            write without faking a request context.
        """
        if userid is None:
            user = get_current_user()
            if user is None:
                raise InsufficientPermissions("listen-later requires a signed-in user")
            userid = user.user_id
        db_id = int(item_id)
        if listen_later:
            await self.mass.music.database.insert_or_replace(
                DB_TABLE_ALBUM_LISTEN_LATER,
                {"item_id": db_id, "userid": userid, "added_at": int(utc_timestamp())},
            )
        else:
            await self.mass.music.database.delete(
                DB_TABLE_ALBUM_LISTEN_LATER, {"item_id": db_id, "userid": userid}
            )
        await self._signal_listen_later_change(db_id)

    async def clear_listen_later_for_all_users(self, item_id: str | int) -> None:
        """
        Take an album off every user's listen-later shelf.

        For the household-wide transitions, where the album stops being a "saved for
        later" candidate for everyone at once rather than for one person: it entered
        the library proper, or it is being deleted. Clearing only the calling user's
        row would leave the album on everyone else's shelf *and* in the library, which
        is exactly the both-views state the mutual exclusivity rule exists to prevent —
        and the sync loop that triggers it has no calling user at all.

        :param item_id: Library album item_id (database id).
        """
        await self.mass.music.database.delete(
            DB_TABLE_ALBUM_LISTEN_LATER, {"item_id": int(item_id)}
        )

    async def has_listen_later_anchor(self, item_id: str | int) -> bool:
        """
        Return whether the album sits on *any* user's listen-later shelf.

        Deliberately household-wide and independent of the calling user: this answers
        "does anybody still want this album", which is what the provider sync loop asks
        before deleting a row whose provider dropped it. Asking it per-user would let a
        background sync — which has no calling user, so reads an empty shelf — delete an
        album that another account has saved.

        :param item_id: Library album item_id (database id).
        """
        return bool(
            await self.mass.music.database.get_row(
                DB_TABLE_ALBUM_LISTEN_LATER, {"item_id": int(item_id)}
            )
        )

    async def listen_later_uris_all_users(self) -> set[str]:
        """
        Return the library uri of every album on any user's listen-later shelf.

        Household-wide, for the Discover row's refresh-debounce snapshot: that signal
        is broadcast to every client, so what it tracks is "did the shelf change for
        anyone", not "for me".
        """
        rows = await self.mass.music.database.get_rows_from_query(
            f"SELECT DISTINCT item_id FROM {DB_TABLE_ALBUM_LISTEN_LATER}", limit=0
        )
        return {f"library://album/{row['item_id']}" for row in rows}

    async def set_release_group(
        self,
        album_item_id: int,
        release_group_mbid: str,
    ) -> None:
        """
        Persist a MusicBrainz release-group ID on a library album, idempotently.

        :param album_item_id: Library album item_id (database id).
        :param release_group_mbid: MusicBrainz release-group UUID to set.
        """
        if not release_group_mbid:
            return
        try:
            album = await self.get_library_item(album_item_id)
        except MusicAssistantError as err:
            self.logger.debug("set_release_group: cannot load album %s: %s", album_item_id, err)
            return
        # Refuse to overwrite — keeps tag-sourced or already-enriched IDs authoritative.
        if album.get_external_id(ExternalID.MB_RELEASEGROUP):
            self.logger.debug(
                "set_release_group: album %s already has MB_RELEASEGROUP — keeping",
                album_item_id,
            )
            return
        album.add_external_id(ExternalID.MB_RELEASEGROUP, release_group_mbid)
        await self.update_item_in_library(album_item_id, album)
        self.logger.debug(
            "set_release_group: wrote %s onto album %s", release_group_mbid, album_item_id
        )

    async def tracks(
        self,
        item_id: str,
        provider_instance_id_or_domain: str,
        in_library_only: bool = False,
        search: str | None = None,
        sort_field: SortField | None = None,
        sort_direction: SortDirection | None = None,
        limit: int | None = 500,
        offset: int = 0,
        favorite: bool | None = None,
        random_seed: int | None = None,
    ) -> list[Track]:
        """
        Return the tracks of an album, searched, sorted and paged.

        The whole album is assembled from the library and the providers once and served
        from the cache for a while; a refresh of the album assembles it anew.

        :param item_id: The album id on the provider, or its library id.
        :param provider_instance_id_or_domain: The provider the id belongs to, or "library".
        :param in_library_only: Only list the tracks that are in the library.
        :param search: Only list the tracks whose name, album name or artist name contains
            this text.
        :param sort_field: Sort field, the disc and track order (TRACK_NUMBER) when omitted.
        :param sort_direction: Sort direction, the field's default when omitted.
        :param limit: Maximum number of tracks to return; 0 returns them all.
        :param offset: Number of tracks to skip.
        :param random_seed: Keep random ordering stable across pages with the same seed.
        :param favorite: Only list the tracks the current user likes (True) or dislikes (False).
        :raises InvalidDataError: When the sort field is not offered for album tracks.
        """
        # an unsupported sort is rejected before the album is assembled
        sort_field, sort_direction = resolve_listing_sort(
            ListingType.ALBUM_TRACKS, sort_field, sort_direction
        )
        # always check if we have a library item for this album (on the user's sources)
        library_album = await self.get_visible_library_item_by_prov_id(
            item_id, provider_instance_id_or_domain
        )
        if not library_album:
            if provider_instance_id_or_domain == "library":
                raise MediaNotFoundError(f"Album {item_id} not found in library")
            tracks = await self._cached_provider_album(item_id, provider_instance_id_or_domain)
        else:
            # respect the current user's provider filter (if any) for both the
            # in-library tracks and the live provider fetches
            allowed_providers = self._ensure_provider_filter(None)
            if in_library_only:
                tracks = await self.get_library_album_tracks(
                    library_album.item_id, provider_filter=allowed_providers
                )
            else:
                tracks = await cached_listing(
                    self.mass,
                    ListingType.ALBUM_TRACKS,
                    cast("str", library_album.uri),
                    lambda: self._assemble_album_tracks(library_album, allowed_providers),
                    item_type=Track,
                    narrowed_to=allowed_providers,
                )
        if favorite is not None:
            tracks = [track for track in tracks if track.favorite is favorite]
        return apply_listing(
            tracks,
            ListingType.ALBUM_TRACKS,
            search=search,
            sort_field=sort_field,
            sort_direction=sort_direction,
            limit=limit,
            offset=offset,
            random_seed=random_seed,
        )

    async def playback_listing(
        self,
        item_id: str,
        provider_instance_id_or_domain: str,
        in_library_only: bool = False,
        sort_field: SortField | None = None,
        sort_direction: SortDirection | None = None,
    ) -> AlbumListing:
        """
        Return the tracks to play for an album, and the entry each of its sources lists for them.

        The tracks are those of the album's tracks listing, in its order. A library album is
        assembled anew from its sources' listings; without listings (an album outside the
        library, or only its library tracks) each track is listed under its own copies.

        :param item_id: The album id on the provider, or its library id.
        :param provider_instance_id_or_domain: The provider the id belongs to, or "library".
        :param in_library_only: Only list the tracks that are in the library.
        :param sort_field: Sort field, the disc and track order (TRACK_NUMBER) when omitted.
        :param sort_direction: Sort direction, the field's default when omitted.
        :raises InvalidDataError: When the sort field is not offered for album tracks.
        """
        # an unsupported sort is rejected before the album is assembled
        sort_field, sort_direction = resolve_listing_sort(
            ListingType.ALBUM_TRACKS, sort_field, sort_direction
        )
        if not in_library_only and (
            library_album := await self.get_library_item_by_prov_id(
                item_id, provider_instance_id_or_domain
            )
        ):
            assembled, _ = await self._assemble(library_album, self._ensure_provider_filter(None))
            return replace(
                assembled,
                tracks=apply_listing(
                    assembled.tracks,
                    ListingType.ALBUM_TRACKS,
                    sort_field=sort_field,
                    sort_direction=sort_direction,
                ),
            )
        return mapped_album_listing(
            await self.tracks(
                item_id,
                provider_instance_id_or_domain,
                in_library_only,
                sort_field=sort_field,
                sort_direction=sort_direction,
                limit=None,
            )
        )

    async def provider_album_tracks(self, album: Album) -> list[Track]:
        """
        Return all tracks of an album a provider lists, as the album's tracks listing does.

        The album goes on the tracks its provider lists without one, so it is not looked up
        again.

        :param album: The album, as its provider lists it.
        """
        if await self.get_visible_library_item_by_prov_id(album.item_id, album.provider):
            return await self.tracks(album.item_id, album.provider, limit=None)
        return apply_listing(
            await self._cached_provider_album(album.item_id, album.provider, album),
            ListingType.ALBUM_TRACKS,
        )

    async def versions(
        self,
        item_id: str,
        provider_instance_id_or_domain: str,
        search: str | None = None,
        sort_field: SortField | None = None,
        sort_direction: SortDirection | None = None,
        limit: int | None = 500,
        offset: int = 0,
        random_seed: int | None = None,
    ) -> list[Album]:
        """
        Return the versions of an album on all providers, searched, sorted and paged.

        :param item_id: The album id on the provider, or its library id.
        :param provider_instance_id_or_domain: The provider the id belongs to, or "library".
        :param search: Only list the versions whose name or artist name contains this text.
        :param sort_field: Sort field, the order the providers list them in (ORIGINAL) when
            omitted.
        :param sort_direction: Sort direction, the field's default when omitted.
        :param limit: Maximum number of versions to return; 0 returns them all.
        :param offset: Number of versions to skip.
        :param random_seed: Keep random ordering stable across pages with the same seed.
        :raises InvalidDataError: When the sort field is not offered for versions.
        """
        return await self._versions_listing(
            item_id,
            provider_instance_id_or_domain,
            lambda provider_id: self._assemble_versions(item_id, provider_id),
            search=search,
            sort_field=sort_field,
            sort_direction=sort_direction,
            limit=limit,
            offset=offset,
            random_seed=random_seed,
        )

    async def resolve_musicbrainz_release_group(
        self, release_group_id: str, allow_update_metadata: bool = True
    ) -> Album:
        """
        Return the album a MusicBrainz release group is, on one of the user's music providers.

        The group's likeliest official editions are tried in turn, and the album is the first
        one a music provider has, found through the links MusicBrainz keeps or, failing
        those, by the edition's barcode. An album already in the library is returned as the
        library album.

        :param release_group_id: MusicBrainz release group id.
        :param allow_update_metadata: Whether the album's metadata may be refreshed on the way.
        :raises ProviderUnavailableError: The MusicBrainz provider is not loaded, or the
            album was not found while a music provider was unavailable.
        :raises MediaNotFoundError: None of the user's music providers has the album.
        :raises ResourceTemporarilyUnavailable: The album was not found while a music
            provider or MusicBrainz could not answer.
        :raises RetriesExhausted: As above, after the retries ran out.
        """
        musicbrainz = self.mass.metadata.musicbrainz
        if musicbrainz is None:
            raise ProviderUnavailableError("MusicBrainz is not available")
        # a heavily reissued album has more editions than one page holds, of which the
        # likeliest few are wanted rather than the whole set
        with self._musicbrainz_request():
            editions = [
                release
                for release in await musicbrainz.browse_releases_by_release_group(
                    release_group_id, complete=False
                )
                if release.status == "Official"
            ]
        # the digital editions of one group carry different ids on the providers, so each
        # edition's own links and barcode are tried, never those of the whole group; the
        # editions linked to the user's own services go first, as only those resolve by link
        services = {source.domain for source in self.mass.music.providers if source.available}
        barcode_lookup = any(
            provider.supports_feature(ProviderFeature.ALBUM_BY_EXTERNAL_ID)
            for provider in self.mass.music.providers
        )
        # an edition none of the user's services can be asked for would spend a turn on a
        # MusicBrainz lookup alone, so only the findable ones are tried
        ranked = sorted(
            (
                edition
                for edition in editions
                if _is_findable_edition(edition, services, barcode_lookup)
            ),
            key=lambda edition: _streaming_edition_rank(release_links(edition), services),
        )
        could_not_answer: MusicAssistantError | None = None
        for edition in ranked[:_MAX_EDITION_LOOKUPS]:
            try:
                with self._musicbrainz_request():
                    release = await musicbrainz.get_release_details(edition.id)
            except InvalidDataError as err:
                # a stale edition costs nothing but its turn
                self.logger.debug("Release %s could not be looked up: %s", edition.id, err)
                continue
            try:
                if album := await self._album_of_release(release, allow_update_metadata):
                    return album
            except TEMPORARY_LOOKUP_ERRORS as err:
                # another edition may still be found
                could_not_answer = err
        if could_not_answer is not None:
            raise could_not_answer
        msg = f"Release group {release_group_id} is not available on any music provider"
        raise MediaNotFoundError(
            msg,
            translation_key=self.not_available_translation_key,
            translation_owner=self.translation_owner,
        )

    async def release_group_copies(
        self,
        editions: Sequence[MusicBrainzReleaseLinks],
        sources: Sequence[MusicProvider],
    ) -> set[ProviderMapping]:
        """
        Return the copies of a release group on the given music sources, as MusicBrainz links them.

        One copy per music service; the services themselves are not asked.

        :param editions: The release group's official editions, with their links.
        :param sources: The music sources a copy may be on.
        """
        services = {source.domain for source in sources}
        linked: list[ProviderMapping] = []
        # the editions of one group carry different ids on a service, so each service's copy
        # comes from the likeliest edition that links to it
        for edition in sorted(
            editions, key=lambda edition: _streaming_edition_rank(edition, services)
        ):
            linked += await provider_mappings_from_urls(
                self.mass,
                edition.urls,
                MediaType.ALBUM,
                exclude_domains={mapping.provider_domain for mapping in linked},
            )
        return set(mappings_within_sources(linked, sources))

    async def get_library_album_tracks(
        self,
        item_id: str | int,
        provider_filter: list[str] | None = None,
    ) -> list[Track]:
        """
        Return in-database album tracks for the given database album.

        :param item_id: The library item ID of the album.
        :param provider_filter: Optional provider instance ID(s) to limit the result to.
        """
        db_id = int(item_id)  # ensure integer
        # pass the album id as preferred album so the track_album subquery in the
        # base query returns this album's disc/track numbers for tracks that
        # appear on multiple albums
        return await self.mass.music.tracks.get_library_items_by_query(
            limit=0,
            provider_filter=provider_filter,
            extra_query_parts=[
                f"tracks.item_id IN (SELECT track_id FROM {DB_TABLE_ALBUM_TRACKS} "
                "WHERE album_id = :album_id)"
            ],
            extra_query_params={"album_id": db_id, "preferred_album_id": db_id},
        )

    async def link_album_tracks(
        self,
        album: Album,
        db_tracks: Sequence[Track],
        release: MusicBrainzRelease | None,
        *,
        link_providers: bool = True,
    ) -> None:
        """
        Carry an album's MusicBrainz identity and provider links over to its library tracks.

        The library tracks at a matching position on the release get its recording id and
        ISRCs. A streaming service's tracks take the release's recordings in order across
        discs, whatever their titles, when the library holds as many of its tracks as the
        release has, numbered from 1 on each disc, and the release links the service's album
        or every length is known and agrees. For each provider the album is mapped to but
        one or more of its library tracks are not, the provider's tracklist is matched to the
        library tracks by ISRC or position and the matching provider tracks are linked.

        :param album: The library album.
        :param db_tracks: The album's library tracks.
        :param release: The album's MusicBrainz release, if it was identified.
        :param link_providers: Whether to link the tracks to the album's providers too.
        """
        if not db_tracks:
            return
        # one tracklist per streaming service, its first mapping standing for it; a local
        # server pushes its own track mappings when it syncs, so its tracklist is left alone
        album_mappings: dict[str, ProviderMapping] = {}
        for mapping in sorted(
            album.provider_mappings,
            key=lambda x: (x.provider_domain, x.provider_instance, x.item_id),
        ):
            provider = self.mass.get_provider(
                mapping.provider_instance, provider_type=MusicProvider
            )
            if provider is None or not provider.is_streaming_provider:
                continue
            album_mappings.setdefault(mapping.provider_domain, mapping)
        track_domains = [
            {x.provider_domain for x in track.provider_mappings} for track in db_tracks
        ]
        async with self.mass.music.database.deferred_commit():
            if release is not None:
                merged = await self._link_tracks_to_release(album, db_tracks, release)
                db_tracks = [x for x in db_tracks if x.item_id not in merged]
            if not link_providers:
                return
            for domain, mapping in album_mappings.items():
                if all(domain in domains for domains in track_domains):
                    continue
                await self._link_tracks_to_provider_album(db_tracks, mapping)

    async def add_item_mapping_as_album_to_library(self, item: ItemMapping) -> Album:
        """
        Add an ItemMapping as an Album to the library.

        This is only used in special occasions as is basically adds an album
        to the db without a lot of mandatory data, such as artists.
        """
        album = self.album_from_item_mapping(item)
        return await self.add_item_to_library(album)

    async def match_provider(
        self, db_album: Album, provider: MusicProvider, strict: bool = True
    ) -> list[ProviderMapping]:
        """
        Try to find a match on the given (streaming) provider for a (database) album.

        Links albums of different providers/qualities together. A provider that supports
        barcode lookups is asked for the album by barcode before it is searched. Sparse
        provider search results only rule out a confident non-match; a candidate that
        still looks ambiguous is confirmed against the full provider album, its tracklist
        and, as a last resort, MusicBrainz before its provider mapping is accepted.
        """
        return await self._match_provider(db_album, provider, strict, _BaseTracksMemo())

    async def match_providers(self, db_album: Album) -> None:
        """
        Try to find match on all (streaming) providers for the provided (database) album.

        This is used to link objects of different providers/qualities together.
        """
        if db_album.provider != "library":
            return  # Matching only supported for database items
        if not db_album.artists:
            return  # guard

        # resolve the base tracklist at most once for the whole match operation
        base_tracks_memo = _BaseTracksMemo()
        # try to find match on all providers
        cur_provider_domains = {
            x.provider_domain for x in db_album.provider_mappings if x.available
        }
        # the links MusicBrainz keeps name the album on the other providers outright, so
        # those providers are linked first and only the remaining ones are searched
        if musicbrainz := self._musicbrainz_link_provider():
            cur_provider_domains |= await self._link_musicbrainz_release(db_album, musicbrainz)
        for provider in self.mass.music.providers:
            if provider.domain in cur_provider_domains:
                continue
            if ProviderFeature.SEARCH not in provider.supported_features:
                continue
            if MediaType.ALBUM not in provider.supported_media_types:
                continue
            if not provider.is_streaming_provider:
                # matching on unique providers is pointless as they push (all) their content to MA
                continue
            if match := await self._match_provider(db_album, provider, True, base_tracks_memo):
                # 100% match, we update the db with the additional provider mapping(s)
                await self.add_provider_mappings(db_album.item_id, match)
                cur_provider_domains.add(provider.domain)

    async def link_playable_copy(
        self, album: Album, allowed: Sequence[str] | None, preferred: Sequence[str]
    ) -> bool:
        """
        Link an album its own sources can not play to the same album on another streaming service.

        The other streaming services the playback may use are searched for the album as strictly
        as the library links albums, the playback user's own services first, until one has it.
        Its copy is added to the album's database row, which is created outside the library for
        an album that has none. A service found not to have the album is not searched for it
        again for a week.

        :param album: The album, as its own service lists it or as the library holds it.
        :param allowed: The provider instances that may serve the playback, None for all.
        :param preferred: The provider instances the playback user owns.
        :return: Whether a playable copy was linked.
        """
        if not album.artists:
            return False
        providers = copy_search_providers(
            self.mass.music.providers, MediaType.ALBUM, album.provider_mappings, allowed, preferred
        )
        if await self._link_musicbrainz_copy(album, providers):
            return True
        # resolve the album's tracklist at most once for all the services searched
        base_tracks_memo = _BaseTracksMemo()
        for provider in providers:
            cache_key = f"{album.uri}.{provider.instance_id}"
            if await self.mass.cache.get(
                cache_key,
                provider=self.mass.music.domain,
                category=CACHE_CATEGORY_MISSING_ALBUM_COPIES,
            ):
                continue
            try:
                matches = await self._match_provider(album, provider, True, base_tracks_memo)
            except PROVIDER_FETCH_ERRORS as err:
                # a failed search says nothing about the album, so it is not remembered
                self.logger.log(
                    provider_fetch_log_level(err),
                    "Could not search %s for album %s: %s",
                    provider.name,
                    album.name,
                    err,
                )
                continue
            if any(mapping.available for mapping in matches):
                stored = await self.store_found_copies(album, matches)
                if any(mapping.available for mapping in stored):
                    self.logger.debug("Linked album %s to %s", album.name, provider.name)
                    return True
            await self.mass.cache.set(
                cache_key,
                True,
                expiration=MISSING_ALBUM_COPY_CACHE_EXPIRATION,
                provider=self.mass.music.domain,
                category=CACHE_CATEGORY_MISSING_ALBUM_COPIES,
            )
        return False

    def album_from_item_mapping(self, item: ItemMapping) -> Album:
        """Create an Album object from an ItemMapping object."""
        # a library item mapping references an item already in the library, which has no
        # mapping to itself, so only a resolvable provider yields a real provider mapping
        provider_mappings: list[dict[str, Any]] = []
        if prov := self.mass.get_provider(item.provider):
            provider_mappings.append(
                {
                    "item_id": item.item_id,
                    "provider_domain": prov.domain,
                    "provider_instance": prov.instance_id,
                    "available": item.available,
                }
            )
        return Album.from_dict({**item.to_dict(), "provider_mappings": provider_mappings})

    async def _add_library_item(self, item: Album, overwrite_existing: bool = False) -> int:
        """Add a new record to the database."""
        if not isinstance(item, Album):  # TODO: Remove this once the codebase is fully typed
            msg = "Not a valid Album object (ItemMapping can not be added to db)"  # type: ignore[unreachable]
            raise InvalidDataError(msg)
        db_id = await self.mass.music.database.insert(
            self.db_table,
            {
                "name": item.name,
                "sort_name": item.sort_name,
                "version": item.version,
                "album_type": item.album_type,
                "year": item.year,
                "metadata": serialize_to_json(item.metadata),
                "search_name": create_safe_string(item.name, True, True),
                "search_sort_name": create_safe_string(item.sort_name or "", True, True),
                "timestamp_added": int(item.date_added.timestamp()) if item.date_added else UNSET,
            },
        )
        # update/set external id lookup table
        await self.set_external_ids(db_id, item.external_ids)
        # update/set provider_mappings table
        await self.set_provider_mappings(db_id, item.provider_mappings)
        # set track artist(s)
        await self._set_album_artists(db_id, item.artists)
        self.logger.debug("added %s to database (id: %s)", item.name, db_id)
        return db_id

    async def _update_library_item(
        self, item_id: str | int, update: Album, overwrite: bool = False
    ) -> None:
        """Update existing record in the database."""
        db_id = int(item_id)  # ensure integer
        cur_item = await self.get_library_item(db_id)
        # 2.10 factored the stored-vs-incoming decision into metadata_for_update, which
        # also fixes the case this branch used to only paper over: an overwrite carrying
        # a bare stub (providers embed those in track payloads) now merges instead of
        # wiping. Critical reception is decided on top of it: model.update() deep-merges
        # CR into a superset, which would keep accolades music-rater has since corrected
        # away, and an overwrite without CR would drop it. The provider's CR replaces
        # the stored one; without one the stored CR stays.
        if cur_item.metadata is None:
            # `metadata` has a default_factory so this should never happen, but the
            # stored_cr read below already guarded for it — keep the two consistent
            # instead of guarding one line and dereferencing on the next.
            cur_item.metadata = MediaItemMetadata()
        stored_cr = cur_item.metadata.critical_reception
        metadata = metadata_for_update(
            cur_item.metadata,
            update.metadata,
            overwrite,
            cur_item.provider_mappings,
            update.provider_mappings,
        )
        metadata.critical_reception = critical_reception_for_update(
            update.metadata.critical_reception if update.metadata else None, stored_cr
        )
        if getattr(update, "album_type", AlbumType.UNKNOWN) != AlbumType.UNKNOWN:
            album_type = update.album_type
        else:
            album_type = cur_item.album_type
        cur_item.external_ids.update(update.external_ids)
        name = update.name if overwrite else cur_item.name
        sort_name = update.sort_name if overwrite else cur_item.sort_name or update.sort_name
        authoritative = AUTHORITATIVE_REFRESH.get() is update
        if overwrite and authoritative:
            # a re-tagged release can lose its edition, which only the files can tell us
            version = update.version
        elif overwrite:
            version = update.version or cur_item.version
        else:
            version = cur_item.version or update.version
        await self.mass.music.database.update(
            self.db_table,
            {"item_id": db_id},
            {
                "name": name,
                "sort_name": sort_name,
                "version": version,
                "year": (update.year or cur_item.year)
                if overwrite
                else (cur_item.year or update.year),
                "album_type": album_type.value,
                "metadata": serialize_to_json(metadata),
                "search_name": create_safe_string(name, True, True),
                "search_sort_name": create_safe_string(sort_name or "", True, True),
                "timestamp_added": int(update.date_added.timestamp())
                if update.date_added
                else UNSET,
            },
        )
        # update/set external id lookup table
        await self.set_external_ids(
            db_id, update.external_ids if overwrite else cur_item.external_ids
        )
        # update/set provider_mappings table
        if overwrite:
            # 2.10's helper is better than what this branch had here: it replaces only
            # the mappings of the providers the incoming item comes from, so a moved
            # file drops its stale row without discarding the mappings other providers
            # wrote for the same album.
            provider_mappings: Iterable[ProviderMapping] = provider_mappings_for_update(
                cur_item.provider_mappings, update.provider_mappings, overwrite
            )
        else:
            # The helper's merge branch is a plain set union, which keeps *both* rows of
            # a mapping that differs only in in_library and leaves the loser to chance.
            # Merge by (provider_instance, item_id) instead. Seed from the update side so
            # refreshed fields (available, url, audio_format, details, is_unique) actually
            # land in the DB; layer cur_item's mappings on top for keys update doesn't
            # know about, and promote in_library=True from cur on collision so a
            # concurrent in_library flip can never get downgraded to False by an update
            # payload that hasn't seen it yet.
            merged: dict[tuple[str, str], ProviderMapping] = {
                (pm.provider_instance, pm.item_id): pm for pm in update.provider_mappings
            }
            for pm in cur_item.provider_mappings:
                key = (pm.provider_instance, pm.item_id)
                existing_pm = merged.get(key)
                if existing_pm is None:
                    merged[key] = pm
                elif pm.in_library and not existing_pm.in_library:
                    # Promote in_library without mutating the caller-supplied `update`
                    # mapping in place (these objects are seeded by reference from
                    # update.provider_mappings); replace with a copy instead.
                    merged[key] = replace(existing_pm, in_library=True)
            provider_mappings = list(merged.values())
        await self.set_provider_mappings(db_id, provider_mappings, overwrite)
        # Library membership and listen-later are mutually exclusive: once an album
        # gains an in_library mapping it graduates out of the listen-later pile, so a
        # saved album that's later added to the library (or synced in) never lingers in
        # both. New rows default listen_later=0, so this only matters on update.
        if any(pm.in_library for pm in provider_mappings):
            # Clear listen-later inline rather than via set_listen_later(): the
            # surrounding update_item_in_library/add_item_to_library re-reads the row
            # and emits a single MEDIA_ITEM_UPDATED once the whole update (incl. the
            # artists set below) has landed. Calling set_listen_later here would add
            # two redundant re-reads plus a premature event for a half-updated row.
            #
            # Unconditional now, and household-wide: `cur_item.listen_later` only ever
            # reported the *calling* user's shelf, so gating on it would leave the album
            # on every other account's shelf while it sits in the library. The delete is
            # a no-op when no shelf row exists, which is the common case.
            await self.clear_listen_later_for_all_users(db_id)
        # set album artist(s)
        artists = update.artists if overwrite else cur_item.artists + update.artists
        await self._set_album_artists(db_id, artists, overwrite=overwrite)
        self.logger.debug("updated %s in database: (id %s)", update.name, db_id)

    async def _get_provider_album_tracks(
        self, item_id: str, provider_instance_id_or_domain: str
    ) -> list[Track]:
        """Return album tracks for the given provider album id."""
        if prov := self.mass.music.get_visible_provider(provider_instance_id_or_domain):
            prov = cast("MusicProvider", prov)
            return await prov.get_album_tracks(item_id)
        return []

    async def _album_tracks_from_provider(
        self, library_album: Album, provider_mapping: ProviderMapping
    ) -> tuple[list[Track], Exception | None]:
        """
        Return one provider's listing for a library album, plus the error if it failed.

        A failed provider yields no tracks and its error, so the caller can skip it and
        still raise when no provider lists the album at all.

        :param library_album: The library album being listed, used for logging.
        :param provider_mapping: The album's mapping on the provider to fetch from.
        """
        try:
            tracks = await self._get_provider_album_tracks(
                provider_mapping.item_id, provider_mapping.provider_instance
            )
        except LoginFailed:
            # an account problem is the user's to fix, not a listing to skip
            raise
        except _SKIPPED_ALBUM_LISTING_ERRORS as err:
            # a mapping outlives what it points at: a subsonic server reissues its
            # ids on a rescan, a streaming release is delisted. losing that one
            # provider's listing is the whole cost -- raising here instead fails
            # the album outright, including the tracks held in the library.
            self.logger.log(
                provider_fetch_log_level(err),
                "Unable to fetch tracks for album %s from provider %s: %s",
                library_album.name,
                provider_mapping.provider_instance,
                err,
            )
            return [], err
        except Exception as err:
            # same cost, but the provider did not wrap its failure. A provider talking to
            # a third-party API can leak a raw client error -- Bandcamp answers HTML
            # instead of JSON and aiohttp raises ContentTypeError, which is no
            # MusicAssistantError and so sailed straight past the arm above, emptying the
            # whole album for someone whose copy is sitting right there in the library.
            # Louder than the expected case: an unwrapped error is a bug in that provider
            # (or here), not ordinary staleness.
            self.logger.warning(
                "album %s: skipping album tracks from %s (unwrapped provider error)",
                library_album.name,
                provider_mapping.provider_instance,
                exc_info=True,
            )
            return [], err
        return tracks, None

    async def _cached_provider_album(
        self, item_id: str, provider_instance_id_or_domain: str, album: Album | None = None
    ) -> list[Track]:
        """
        Return the tracks of an album that is not in the library, served from the cache.

        :param item_id: The album id on the provider.
        :param provider_instance_id_or_domain: The provider the id belongs to.
        :param album: The album, when the caller holds it already.
        """
        # resolved once and then pinned, so the tracks and the album they are backfilled
        # from come from the same (visible) account even if it drops mid-request
        provider = self.mass.music.resolve_visible_provider(provider_instance_id_or_domain)
        return await cached_listing(
            self.mass,
            ListingType.ALBUM_TRACKS,
            create_uri(MediaType.ALBUM, provider.instance_id, item_id),
            lambda: self._list_provider_album(item_id, provider.instance_id, album),
            item_type=Track,
        )

    async def _list_provider_album(
        self, item_id: str, provider_instance_id: str, album: Album | None = None
    ) -> Listing[Track]:
        """
        Return the tracks of an album that is not in the library, as the provider lists them.

        :param item_id: The album id on the provider.
        :param provider_instance_id: The provider instance to list the album from.
        :param album: The album, when the caller holds it already.
        """
        # the pinned account dropping before the fill is raised, not kept as an empty listing
        prov = cast(
            "MusicProvider", self.mass.music.resolve_visible_provider(provider_instance_id, True)
        )
        album_tracks = await prov.get_album_tracks(item_id)
        await self._backfill_album_on_tracks(album_tracks, item_id, provider_instance_id, album)
        return Listing(album_tracks)

    async def _assemble_album_tracks(
        self, library_album: Album, allowed_providers: list[str] | None
    ) -> Listing[Track]:
        """
        Return the tracks of a library album: its library tracks plus what its providers add.

        :param library_album: The library album.
        :param allowed_providers: The provider instances the listing is limited to, if any.
        """
        assembled, complete = await self._assemble(library_album, allowed_providers)
        return Listing(assembled.tracks, complete=complete)

    async def _assemble(
        self, library_album: Album, allowed_providers: list[str] | None
    ) -> tuple[AlbumListing, bool]:
        """
        Assemble a library album from its library tracks and its providers' listings.

        A failing provider lookup leaves the listing incomplete, and is only raised when it
        leaves nothing to play; a source that is not loaded leaves it incomplete as well.
        A library track without a copy on a streaming service yet is linked to the matching
        track in that service's listing.

        :param library_album: The library album.
        :param allowed_providers: The provider instances the listing is limited to, if any.
        :return: The tracks with the entry each source lists for them, and whether every
            source answered.
        """
        db_items = await self.get_library_album_tracks(
            library_album.item_id, provider_filter=allowed_providers
        )
        # return all (unique) items from all providers
        # because we are returning the items from all providers combined,
        # we need to make sure that we don't return duplicates
        listings: list[tuple[str, list[Track]]] = []
        lookup_error: Exception | None = None
        unanswered = False
        fetched: set[tuple[str, str]] = set()
        for provider_mapping in library_album.provider_mappings:
            if not provider_mapping.available or (
                allowed_providers is not None
                and provider_mapping.provider_instance not in allowed_providers
            ):
                continue
            # an unavailable mapped instance hands the lookup to another (visible) account
            # of the service, which would list the album a second time over
            own_instance = self.mass.music.get_visible_provider(provider_mapping.provider_instance)
            # a source that is not loaded (yet) answers nothing, so the listing is not kept
            unanswered = unanswered or own_instance is None
            own_lookup = (
                own_instance is not None
                and own_instance.instance_id == provider_mapping.provider_instance
            )
            served_by = (
                own_instance.instance_id if own_instance else provider_mapping.provider_instance
            )
            listing = (served_by, provider_mapping.item_id)
            if listing in fetched:
                continue
            fetched.add(listing)
            provider_tracks, err = await self._album_tracks_from_provider(
                library_album, provider_mapping
            )
            if err is not None:
                # one provider that no longer lists the album must not hide the other
                # providers' tracks
                lookup_error = err
                if own_lookup and isinstance(err, MediaNotFoundError):
                    await self.mass.music.mark_provider_mapping_unavailable(
                        library_album, provider_mapping
                    )
                continue
            listings.append((served_by, provider_tracks))
        for db_track, source in album_track_backfills(
            db_items, [provider_tracks for _, provider_tracks in listings]
        ):
            await self._set_album_track(
                db_id=int(library_album.item_id),
                db_track_id=int(db_track.item_id),
                track=source,
            )
            db_track.disc_number = source.disc_number
            db_track.disc_subtitle = source.disc_subtitle
            db_track.track_number = source.track_number
        # a local server pushes its own track mappings when it syncs, so only a streaming
        # service's listing links the library tracks to its copies
        for served_by, provider_tracks in listings:
            provider = self.mass.get_provider(served_by, provider_type=MusicProvider)
            if provider is not None and provider.is_streaming_provider:
                await self._link_provider_tracks(db_items, provider.domain, provider_tracks)
        assembled = _drop_renamed_copies(album_listing(db_items, listings), db_items)
        assembled = _drop_finer_splits(assembled, db_items, listings)
        # a reference to the album, which carries no user's favorite state
        album_mapping = ItemMapping.from_item(library_album)
        for track in assembled.tracks:
            if track.provider != "library":
                track.album = album_mapping
        # a source's own entry of a track plays in its place when that source plays the album
        for own_entries in assembled.own_entries.values():
            for entry in own_entries.values():
                entry.album = album_mapping
        if lookup_error is not None and not any(track.available for track in assembled.tracks):
            # nothing could be played at all, so surface the reason instead of an empty list
            raise lookup_error
        return assembled, lookup_error is None and not unanswered

    async def _assemble_versions(
        self, item_id: str, provider_instance_id_or_domain: str
    ) -> Listing[Album]:
        """Return all versions of an album we can find on all providers."""
        album = await self.get_provider_item(item_id, provider_instance_id_or_domain)
        streaming_search_query = (
            f"{album.artists[0].name} - {album.name}" if album.artists else album.name
        )

        async def _find_versions(provider: MusicProvider) -> list[Album]:
            # TODO: filter by artists in db for non-streaming providers
            search_query = streaming_search_query if provider.is_streaming_provider else album.name
            versions = [
                prov_item
                for prov_item in await self.search(search_query, provider.instance_id)
                if loose_compare_strings(album.name, prov_item.name)
                and compare_artists(prov_item.artists, album.artists, any_match=True)
                # make sure that the 'base' version is NOT included
                and not album.provider_mappings.intersection(prov_item.provider_mappings)
            ]
            if ProviderFeature.ALBUM_VERSIONS in provider.supported_features:
                # Call the specialized function in addition to searching to
                # handle cases where the provider hasn't merged the album
                # variants
                if mapped_id := next(
                    (
                        p.item_id
                        for p in album.provider_mappings
                        if p.provider_instance == provider.instance_id
                    ),
                    None,
                ):
                    versions.extend(await provider.get_album_versions(mapped_id))
            return versions

        return await self._gather_provider_versions(_find_versions)

    async def _backfill_album_on_tracks(
        self,
        album_tracks: list[Track],
        item_id: str,
        provider_instance: str,
        album: Album | None = None,
    ) -> None:
        """
        Fill in the parent album and its image on provider album tracks that omit them.

        :param album_tracks: The album tracks as listed by the provider.
        :param item_id: The provider album id.
        :param provider_instance: The exact provider instance the album tracks come from.
        :param album: The provider album, when the caller holds it already.
        """
        # some album-track listings omit the parent album and its image; backfill both
        # from the provider album so the queue shows the album name and artwork.
        if not album_tracks or (album_tracks[0].album and album_tracks[0].image):
            return
        prov_album = album
        if prov_album is None or not (prov_album.image or album_tracks[0].image):
            # a held album without the image the tracks lack is looked up after all
            prov_album = await self.get_provider_item(
                item_id, provider_instance, strict_provider_instance=True
            )
        album_mapping = ItemMapping.from_item(prov_album)
        for track in album_tracks:
            if prov_album.image and not track.image:
                track.metadata.add_image(prov_album.image)
            if track.album is None:
                track.album = album_mapping

    async def _verify_musicbrainz_mapping(self, db_item: Album, mapping: ProviderMapping) -> bool:
        """Return True if a linked album exists on the provider, checked for Apple Music only."""
        # MusicBrainz links Apple Music albums per storefront, so a linked album may not
        # exist in the user's storefront; the other providers' catalogs are worldwide
        if mapping.provider_domain != "apple_music":
            return True
        try:
            await self.get_provider_item(
                mapping.item_id, mapping.provider_instance, allow_fallback=False
            )
        except MusicAssistantError, aiohttp.ClientError, TimeoutError:
            return False
        return True

    def _is_musicbrainz_duplicate(self, db_item: Album, holder: Album) -> bool:
        """Return True if the album holding a linked album is not identified as another release."""
        # an identified album is the release whose links are being added
        return bool(db_item.mbid) and holder.mbid in (None, db_item.mbid)

    async def _link_tracks_to_release(
        self, album: Album, db_tracks: Sequence[Track], release: MusicBrainzRelease
    ) -> set[str]:
        """
        Fill the recording ids and ISRCs of a release in on the library tracks at its positions.

        The ISRCs the tracks have that their recordings lack are logged once per release.

        :return: The ids of the library tracks merged away into another one.
        """
        by_position = {
            (medium.position, track.position): track
            for medium in release.media
            for track in medium.tracks
            if track.position and track.recording
        }
        # MagicISRC numbers the tracks of a release across its mediums
        track_numbers = {
            track.id: number for number, track in enumerate(_release_tracks(release), 1)
        }
        in_order = await self._release_tracks_in_order(album, db_tracks, release)
        missing_isrcs: dict[int, str] = {}
        merged: set[str] = set()
        for db_track in db_tracks:
            if db_track.item_id in merged:
                continue
            if (release_track := in_order.get(db_track.item_id)) is None:
                # a digital release stores its single disc as disc 0 or 1
                release_track = by_position.get((db_track.disc_number or 1, db_track.track_number))
                if release_track is None or not _recording_matches_track(release_track, db_track):
                    continue
            if (recording := release_track.recording) is None:
                continue
            if db_track.mbid in (None, recording.id) and (
                missing := sorted(_isrcs(db_track) - _recording_isrcs(recording))
            ):
                # MagicISRC accepts one ISRC per track position
                missing_isrcs[track_numbers[release_track.id]] = missing[0]
            changed = fill_track_from_recording(db_track, recording)
            if not changed and db_track.metadata.last_musicbrainz_lookup is not None:
                continue
            db_track.metadata.last_musicbrainz_lookup = int(time())
            merged |= await self.mass.music.tracks.merge_recording_duplicates(db_track)
            await self.mass.music.tracks.update_item_in_library(db_track.item_id, db_track)
        if missing_isrcs:
            log_once(
                self.logger,
                self._logged_hints,
                ("release_isrcs", release.id),
                logging.DEBUG,
                'Album "%s" has ISRCs MusicBrainz lacks, add them all at once with MagicISRC: %s?%s',
                release.title,
                MAGICISRC_URL,
                urlencode(
                    {
                        "mbid": release.id,
                        **{f"isrc{number}": isrc for number, isrc in sorted(missing_isrcs.items())},
                    }
                ),
            )
        return merged

    async def _release_tracks_in_order(
        self, album: Album, db_tracks: Sequence[Track], release: MusicBrainzRelease
    ) -> dict[str, MusicBrainzTrack]:
        """Return the release track per library track of a service lining up with the release."""
        release_tracks = _release_tracks(release)
        streaming = {
            x.provider_instance
            for track in db_tracks
            for x in track.provider_mappings
            if (
                provider := self.mass.get_provider(
                    x.provider_instance, return_unavailable=True, provider_type=MusicProvider
                )
            )
            and provider.is_streaming_provider
        }
        # a local file carries its own recording id and is numbered as the user tagged it, so
        # a track that is also a local file is left to the title check
        streaming_tracks = [
            track
            for track in db_tracks
            if all(x.provider_instance in streaming for x in track.provider_mappings)
        ]
        domains = {x.provider_domain for track in streaming_tracks for x in track.provider_mappings}
        linked_albums = await _linked_albums(release)
        in_order: dict[str, MusicBrainzTrack] = {}
        for domain in sorted(domains):
            service_tracks = sorted(
                (
                    track
                    for track in streaming_tracks
                    if any(x.provider_domain == domain for x in track.provider_mappings)
                ),
                key=lambda track: (track.disc_number or 1, track.track_number or 0),
            )
            # a service lines up when it has every track of the release, numbered from 1 on each
            # disc, and the release links its album or every length is known and agrees, so
            # their titles need not match
            if len(service_tracks) != len(release_tracks) or not _numbered_from_one(service_tracks):
                continue
            pairs = list(zip(service_tracks, release_tracks, strict=True))
            linked = any(
                (x.provider_domain, x.item_id) in linked_albums
                for x in album.provider_mappings
                if x.provider_domain == domain
            )
            agreeing = [_lengths_agree(release_track, track) for track, release_track in pairs]
            if differing := [
                number for number, agrees in enumerate(agreeing, 1) if agrees is False
            ]:
                log_once(
                    self.logger,
                    self._logged_hints,
                    ("release_lengths", release.id, domain),
                    logging.DEBUG,
                    (
                        'MusicBrainz links album "%s" on %s to release '
                        "https://musicbrainz.org/release/%s, but the lengths of tracks %s (counted "
                        "across discs) differ; if %s plays another version, remove the link from "
                        "the release"
                    )
                    if linked
                    else (
                        'Album "%s" on %s has the track count of MusicBrainz release '
                        "https://musicbrainz.org/release/%s, but the lengths of tracks %s (counted "
                        "across discs) differ; it may be another edition on %s or a wrong length "
                        "on MusicBrainz, compare with another service"
                    ),
                    album.name,
                    domain,
                    release.id,
                    ", ".join(map(str, differing)),
                    domain,
                )
            if not linked and not all(agreeing):
                continue
            for track, release_track in pairs:
                recording = release_track.recording
                # the order alone does not outweigh another recording id the track holds
                if recording and track.mbid in (None, recording.id):
                    in_order.setdefault(track.item_id, release_track)
        return in_order

    async def _link_musicbrainz_release(
        self, db_album: Album, musicbrainz: MusicbrainzProvider
    ) -> set[str]:
        """
        Link a library album to the providers MusicBrainz knows its release on.

        The release group's single official digital edition with the album's track count is
        the same album, so its links are added after the release's own.

        :param db_album: The library album under match.
        :param musicbrainz: The MusicBrainz provider.
        :return: The provider domains linked, for the search to skip.
        """
        resolved: list[MusicBrainzRelease] = []
        db_tracks = await self.get_library_album_tracks(db_album.item_id)
        explicit = is_explicit_album(db_album, db_tracks)

        async def resolve_release() -> MusicBrainzRelease | None:
            if release := await musicbrainz.resolve_release(db_album, explicit=explicit):
                resolved.append(release)
            return release

        async with musicbrainz.aggregate_answer(
            MediaType.ALBUM, musicbrainz.aggregate_evidence(db_album)
        ):
            linked = await self._link_musicbrainz_entity(db_album, resolve_release)
            if resolved and self.mass.provider_proxy.active and db_tracks:
                linked |= await self._link_musicbrainz_entity(
                    db_album,
                    partial(
                        musicbrainz.digital_edition,
                        resolved[0],
                        len(db_tracks),
                        explicit=explicit,
                    ),
                )
        return linked

    async def _link_musicbrainz_copy(
        self, album: Album, providers: Sequence[MusicProvider]
    ) -> bool:
        """
        Link an album to a playable copy on one of the given services, as MusicBrainz links it.

        Only the provider proxy's aggregate and MA's own cache are read, so this adds no
        MusicBrainz request to the wait for the playback.

        :param album: The album, as its own service lists it or as the library holds it.
        :param providers: The streaming services to link a copy on, in the order to try them.
        :return: Whether a playable copy was linked.
        """
        if (
            not providers
            or not self.mass.provider_proxy.active
            or not (musicbrainz := self._musicbrainz_link_provider())
        ):
            return False
        try:
            linked = mappings_within_sources(
                await self._musicbrainz_linked_albums(album, musicbrainz), providers
            )
        except (MusicAssistantError, aiohttp.ClientError, TimeoutError) as err:
            self.logger.debug("Album %s not linked through MusicBrainz: %s", album.name, err)
            return False
        linked_by_instance = {mapping.provider_instance: mapping for mapping in linked}
        for provider in providers:
            if not (mapping := linked_by_instance.get(provider.instance_id)):
                continue
            try:
                prov_album = await self.get_provider_item(
                    mapping.item_id,
                    mapping.provider_instance,
                    allow_fallback=False,
                    strict_provider_instance=True,
                )
            except PROVIDER_FETCH_ERRORS as err:
                self.logger.log(
                    provider_fetch_log_level(err),
                    "Could not fetch album %s from %s: %s",
                    album.name,
                    provider.name,
                    err,
                )
                continue
            if any(copy.available for copy in prov_album.provider_mappings):
                stored = await self.store_found_copies(album, prov_album.provider_mappings)
                if any(copy.available for copy in stored):
                    self.logger.debug(
                        "Linked album %s to %s through MusicBrainz", album.name, provider.name
                    )
                    return True
        return False

    async def _musicbrainz_linked_albums(
        self, album: Album, musicbrainz: MusicbrainzProvider
    ) -> list[ProviderMapping]:
        """
        Return the albums MusicBrainz links an album's release to, from the aggregate only.

        For a library album, the release group's single official digital edition with its
        track count adds the services the release does not link.

        :param album: The album, as its own service lists it or as the library holds it.
        :param musicbrainz: The MusicBrainz provider.
        """
        edition: MusicBrainzBarcodeRelease | None = None
        db_tracks: Sequence[Track] = ()
        if album.provider == "library":
            db_tracks = await self.get_library_album_tracks(album.item_id)
        explicit = is_explicit_album(album, db_tracks)
        async with musicbrainz.aggregate_answer(
            MediaType.ALBUM, musicbrainz.aggregate_evidence(album), aggregate_only=True
        ):
            release = await musicbrainz.resolve_release(
                album, explicit=explicit, aggregate_only=True
            )
            if release is None:
                return []
            if db_tracks:
                edition = await musicbrainz.digital_edition(
                    release, len(db_tracks), explicit=explicit
                )
        linked = await provider_mappings_from_urls(
            self.mass, relation_urls(release.relations), MediaType.ALBUM, exclude_domains=set()
        )
        if edition is not None:
            linked += await provider_mappings_from_urls(
                self.mass,
                relation_urls(edition.relations),
                MediaType.ALBUM,
                exclude_domains={mapping.provider_domain for mapping in linked},
            )
        return linked

    async def _link_tracks_to_provider_album(
        self, db_tracks: Sequence[Track], mapping: ProviderMapping
    ) -> None:
        """Link the tracks of a provider album to the library tracks they are."""
        try:
            provider_tracks = await self._get_provider_album_tracks(
                mapping.item_id, mapping.provider_instance
            )
        except PROVIDER_FETCH_ERRORS as err:
            self.logger.debug(
                "Album tracks unavailable for %s on %s: %s",
                mapping.item_id,
                mapping.provider_instance,
                err,
            )
            return
        await self._link_provider_tracks(db_tracks, mapping.provider_domain, provider_tracks)

    async def _link_provider_tracks(
        self, db_tracks: Sequence[Track], provider_domain: str, provider_tracks: Sequence[Track]
    ) -> None:
        """
        Link each library track without a copy on a provider to the provider's track it is.

        The links are stored and put on the given library tracks as well.

        :param db_tracks: The album's library tracks.
        :param provider_domain: The domain of the provider that lists the provider tracks.
        :param provider_tracks: The provider's tracklist of the album.
        """
        links = [
            (db_track, provider_track)
            for db_track in db_tracks
            if not any(x.provider_domain == provider_domain for x in db_track.provider_mappings)
            and (provider_track := _matching_provider_track(db_track, provider_tracks)) is not None
        ]
        if not links:
            return
        async with self.mass.music.database.deferred_commit():
            for db_track, provider_track in links:
                db_track.provider_mappings.update(
                    await self.mass.music.tracks.add_unclaimed_provider_mappings(
                        db_track.item_id, provider_track.provider_mappings
                    )
                )

    def _library_match_names(self, item: Album | ItemMapping) -> list[str]:
        """Return the normalized album names, with and without a spelled-out retail suffix."""
        base_name = create_safe_string(strip_album_retail_suffix(item.name), True, True)
        return [base_name, *(f"{base_name}{suffix}" for suffix in ALBUM_RETAIL_SUFFIX_KEYS)]

    async def _confirm_library_candidate(self, db_item: Album, item: Album | ItemMapping) -> bool:
        """
        Return True if a library album is the same album as the one being added.

        An edition that cannot be decided on the albums' own metadata is escalated to
        tracklists and MusicBrainz, so an ambiguous album is linked to the album it
        belongs to instead of becoming a second library entry.
        """
        if not isinstance(item, Album):
            return await super()._confirm_library_candidate(db_item, item)
        evidence = compare_album_evidence(db_item, item, strict=True)
        if evidence != AlbumMatchEvidence.INSUFFICIENT:
            return evidence == AlbumMatchEvidence.MATCH
        provider = self.mass.get_provider(item.provider, provider_type=MusicProvider)
        if provider is None or provider.instance_id != item.provider:
            # only the exact provider instance the album came from may be fingerprinted,
            # never a same-domain fallback pointing at a different account/server
            return False
        evidence = await self._resolve_album_evidence(
            db_item, item, provider, True, _BaseTracksMemo()
        )
        return evidence == AlbumMatchEvidence.MATCH

    async def _match_provider(
        self,
        db_album: Album,
        provider: MusicProvider,
        strict: bool,
        base_tracks_memo: _BaseTracksMemo,
    ) -> list[ProviderMapping]:
        """Match one provider by barcode, then by search, and return the confirmed mappings."""
        self.logger.debug("Trying to match album %s on provider %s", db_album.name, provider.name)
        matches: list[ProviderMapping] = []
        if ProviderFeature.ALBUM_BY_EXTERNAL_ID in provider.supported_features:
            matches = await self._match_provider_by_barcode(
                db_album, provider, strict, base_tracks_memo
            )
        # a barcode hit makes the search unnecessary
        search_results: list[Album] = []
        if not matches:
            search_str = (
                f"{db_album.artists[0].name} - {db_album.name}"
                if db_album.artists
                else db_album.name
            )
            search_results = await self.search(
                search_str, provider.instance_id, limit=MATCH_SEARCH_LIMIT
            )
        for search_result_item in search_results:
            if not search_result_item.available:
                continue
            # a sparse search result only rules out a confident non-match; a MATCH or an
            # ambiguous (INSUFFICIENT) candidate is confirmed against the full album below
            if (
                compare_album_evidence(db_album, search_result_item, strict=strict)
                == AlbumMatchEvidence.NO_MATCH
            ):
                continue
            # search results can be simplified objects, so fetch the full provider album
            prov_album = await self.get_provider_item(
                search_result_item.item_id,
                search_result_item.provider,
                fallback=search_result_item,
            )
            evidence = await self._resolve_album_evidence(
                db_album, prov_album, provider, strict, base_tracks_memo
            )
            if evidence == AlbumMatchEvidence.MATCH:
                matches.extend(prov_album.provider_mappings)
        if not matches:
            self.logger.debug(
                "Could not find match for Album %s on provider %s",
                db_album.name,
                provider.name,
            )
        return matches

    async def _match_provider_by_barcode(
        self,
        db_album: Album,
        provider: MusicProvider,
        strict: bool,
        base_tracks_memo: _BaseTracksMemo,
    ) -> list[ProviderMapping]:
        """Return the mappings of the provider album one of the base album's barcodes resolves to."""
        # the order only makes the choice of looked-up barcodes deterministic
        for barcode in sorted(_canonical_album_barcodes(db_album))[:MAX_EXTERNAL_ID_MATCH_LOOKUPS]:
            try:
                prov_album = await provider.get_album_by_external_id(barcode, ExternalID.BARCODE)
                if prov_album is None:
                    continue
                # a lookup result can be a simplified object, so fetch the full provider album
                prov_album = await self.get_provider_item(
                    prov_album.item_id, prov_album.provider, fallback=prov_album
                )
            except EXTERNAL_ID_LOOKUP_ERRORS as err:
                self.logger.debug(
                    "Barcode %s lookup on provider %s failed: %s", barcode, provider.name, err
                )
                continue
            if not prov_album.available:
                continue
            # the queried barcode is the query, not evidence: it is left out of the scored
            # copy so name, artist, year and the tracklist decide, while a second,
            # independently agreeing barcode still counts
            candidate = replace(
                prov_album,
                external_ids={
                    (kind, value)
                    for kind, value in prov_album.external_ids
                    if not (kind == ExternalID.BARCODE and barcode_to_upc(value) == barcode)
                },
            )
            evidence = await self._resolve_album_evidence(
                db_album, candidate, provider, strict, base_tracks_memo
            )
            if evidence == AlbumMatchEvidence.MATCH:
                return list(prov_album.provider_mappings)
        return []

    async def _resolve_external_id(
        self, external_id: str, external_id_type: ExternalID
    ) -> Album | None:
        """
        Return the album an external id names on one of the user's music providers, if any.

        :param external_id: The external identifier.
        :param external_id_type: Type of the identifier.
        :raises ProviderUnavailableError: A MusicBrainz id is asked for while the MusicBrainz
            provider is not loaded.
        :raises MusicAssistantError: One of TEMPORARY_LOOKUP_ERRORS, when the album was not
            found while a music provider or MusicBrainz could not answer.
        """
        if external_id_type == ExternalID.MB_RELEASEGROUP:
            with contextlib.suppress(MediaNotFoundError):
                return await self.resolve_musicbrainz_release_group(
                    external_id, allow_update_metadata=False
                )
            return None
        if external_id_type == ExternalID.MB_ALBUM:
            return await self._album_by_release_id(external_id)
        return await super()._resolve_external_id(external_id, external_id_type)

    async def _album_by_release_id(self, release_id: str) -> Album | None:
        """
        Return the album a MusicBrainz release is on one of the user's music providers, if any.

        The album carries the release's group id, unless it has one of its own.

        :param release_id: MusicBrainz release id.
        :raises ProviderUnavailableError: The MusicBrainz provider is not loaded.
        :raises MusicAssistantError: One of TEMPORARY_LOOKUP_ERRORS, when the album was not
            found while a music provider or MusicBrainz could not answer.
        """
        musicbrainz = self.mass.metadata.musicbrainz
        if musicbrainz is None:
            raise ProviderUnavailableError("MusicBrainz is not available")
        try:
            with self._musicbrainz_request():
                async with musicbrainz.aggregate_answer(
                    MediaType.ALBUM, AggregateEvidence(mbid=release_id), group_listing=False
                ):
                    release = await musicbrainz.get_release_details(release_id)
        except InvalidDataError as err:
            self.logger.debug("Release %s could not be looked up: %s", release_id, err)
            return None
        album = await self._album_of_release(release, allow_update_metadata=False)
        if (
            album
            and release.release_group
            and not album.get_external_id(ExternalID.MB_RELEASEGROUP)
        ):
            # the artist discography finds a stored album by its release group
            album.add_external_id(ExternalID.MB_RELEASEGROUP, release.release_group.id)
        return album

    async def _album_of_release(
        self, release: MusicBrainzRelease, allow_update_metadata: bool
    ) -> Album | None:
        """
        Return the album a MusicBrainz release is on one of the user's music providers, if any.

        The album is found through the links MusicBrainz keeps or, failing those, by the
        release's barcode. An album already in the library is returned as the library album.

        :param release: The MusicBrainz release, with its links, barcode and artist credits.
        :param allow_update_metadata: Whether the album's metadata may be refreshed on the way.
        :raises MusicAssistantError: One of TEMPORARY_LOOKUP_ERRORS, when the album was not
            found while a music provider could not answer.
        """
        could_not_answer: MusicAssistantError | None = None
        linked = await self._linked_provider_mappings(release.relations)
        try:
            if album := await self._first_available_album(
                linked, release.id, allow_update_metadata
            ):
                return album
        except TEMPORARY_LOOKUP_ERRORS as err:
            # a linked provider in trouble is still asked by barcode, as are the others
            could_not_answer = err
        # a barcode lookup asks the providers in turn, so it is spent only when none of the
        # links resolves; a linked provider is asked too, as its link may be stale
        album = await self._album_by_release_barcode(release, allow_update_metadata)
        if album is None and could_not_answer is not None:
            raise could_not_answer
        return album

    async def _album_by_release_barcode(
        self, release: MusicBrainzRelease, allow_update_metadata: bool
    ) -> Album | None:
        """
        Return the album the first music provider has under a release's barcode, if any.

        Only an album that is the release, by title and primary artist, and that its
        provider still serves, counts.

        :param release: The MusicBrainz release, with its barcode and artist credits.
        :param allow_update_metadata: Whether the album's metadata may be refreshed on the way.
        :raises MusicAssistantError: One of TEMPORARY_LOOKUP_ERRORS, when the album was not
            found while a music provider could not answer.
        """
        if not release.barcode or not is_valid_barcode(release.barcode):
            return None
        # a barcode gets reused, and a provider answers with the first album carrying it
        return await self._provider_item_by_external_id(
            barcode_to_upc(release.barcode),
            ExternalID.BARCODE,
            accept=lambda album: release_matches_album(release, album),
            fetch=lambda album: self._first_available_album(
                list(album.provider_mappings), release.id, allow_update_metadata
            ),
        )

    async def _first_available_album(
        self,
        candidates: Sequence[ProviderMapping],
        release_id: str,
        allow_update_metadata: bool,
    ) -> Album | None:
        """
        Return the first candidate its provider still serves as an album, if any.

        :param candidates: The albums on the user's music sources, in the order to try them.
        :param release_id: MusicBrainz id of the release the candidates are, for the log.
        :param allow_update_metadata: Whether the album's metadata may be refreshed on the way.
        :raises MusicAssistantError: One of TEMPORARY_LOOKUP_ERRORS, when no candidate is
            served while a music provider could not answer.
        """
        could_not_answer: MusicAssistantError | None = None
        for candidate in candidates:
            try:
                library_album = await self.get_library_item_by_prov_id(
                    candidate.item_id, candidate.provider_instance
                )
                # a copy its provider no longer had is asked for again
                if library_album and _copy_available(library_album, candidate):
                    return await self.get(
                        library_album.item_id,
                        "library",
                        allow_update_metadata=allow_update_metadata,
                    )
                # the candidate names one of the user's own sources, so an unavailable one
                # must not fall back to another account of the same service
                return await self.get_provider_item(
                    candidate.item_id,
                    candidate.provider_instance,
                    allow_fallback=False,
                    strict_provider_instance=True,
                )
            except EXTERNAL_ID_LOOKUP_ERRORS as err:
                self.logger.debug(
                    "Release %s is not available as album %s on %s: %s",
                    release_id,
                    candidate.item_id,
                    candidate.provider_instance,
                    err,
                )
                provider = self.mass.get_provider(
                    candidate.provider_instance, return_unavailable=True
                )
                source = provider.name if provider else candidate.provider_instance
                if unanswered := self._unanswered_lookup_error(err, source):
                    could_not_answer = unanswered
        if could_not_answer is not None:
            raise could_not_answer
        return None

    async def _resolve_album_evidence(
        self,
        db_album: Album,
        prov_album: Album,
        provider: MusicProvider,
        strict: bool,
        base_tracks_memo: _BaseTracksMemo,
    ) -> AlbumMatchEvidence:
        """
        Return the match evidence for a fully-fetched provider album.

        An ambiguous album is escalated to ordered track fingerprints and, only if those
        stay inconclusive, to MusicBrainz; a mapping is accepted only on a MATCH.

        :param provider: The exact provider instance the candidate album was matched on;
            its tracklist is fetched directly so a same-domain fallback can never
            fingerprint the candidate against a different account/server.
        """
        evidence = compare_album_evidence(db_album, prov_album, strict=strict)
        if evidence != AlbumMatchEvidence.INSUFFICIENT:
            return evidence
        # ambiguous metadata: resolve conservatively with ordered track fingerprints
        base_tracks = await self._resolve_base_album_tracks(db_album, base_tracks_memo)
        try:
            compare_tracks = await provider.get_album_tracks(prov_album.item_id)
        except PROVIDER_FETCH_ERRORS as err:
            # the candidate tracklist is unavailable: treat it as absent and let MusicBrainz decide
            self.logger.debug(
                "Album tracks unavailable for %s on %s: %s",
                prov_album.item_id,
                provider.instance_id,
                err,
            )
            compare_tracks = []
        evidence = compare_album_evidence(
            db_album,
            prov_album,
            strict=strict,
            base_tracks=base_tracks,
            compare_tracks=compare_tracks,
        )
        if evidence != AlbumMatchEvidence.INSUFFICIENT:
            return evidence
        # tracklists could not resolve it either: consult MusicBrainz as a last resort
        return await self._musicbrainz_album_evidence(db_album, prov_album)

    async def _resolve_base_album_tracks(
        self, db_album: Album, base_tracks_memo: _BaseTracksMemo
    ) -> list[Track] | None:
        """Return the memoized base tracklist, resolving it once on first use."""
        if not base_tracks_memo.resolved:
            base_tracks_memo.tracks = await self._load_base_album_tracks(db_album)
            base_tracks_memo.resolved = True
        return base_tracks_memo.tracks

    async def _load_base_album_tracks(self, db_album: Album) -> list[Track] | None:
        """
        Return a complete, ordered base tracklist to fingerprint against.

        Iterates the album's existing provider mappings in a deterministic order and
        returns the first loaded provider's full tracklist whose disc/track positions can
        be trusted. A provider-sourced tracklist is used rather than the stored library
        tracks because those can be an incomplete subset (individually added tracks), and
        an incomplete base would make a track-count difference look like a real conflict.
        """
        for mapping in sorted(
            db_album.provider_mappings,
            key=lambda mapping: (
                mapping.provider_domain,
                mapping.provider_instance,
                mapping.item_id,
            ),
        ):
            if not mapping.available:
                continue
            provider = self.mass.get_provider(mapping.provider_instance, return_unavailable=True)
            if (
                provider is None
                or provider.instance_id != mapping.provider_instance
                or not provider.available
            ):
                # only trust the exact, currently-available provider instance and never a
                # same-domain fallback pointing at a different account/server
                continue
            try:
                provider_tracks = await self._get_provider_album_tracks(
                    mapping.item_id, mapping.provider_instance
                )
            except PROVIDER_FETCH_ERRORS as err:
                # this mapping's tracklist is unavailable: try the next existing mapping
                self.logger.debug(
                    "Base album tracks unavailable for %s on %s: %s",
                    mapping.item_id,
                    mapping.provider_instance,
                    err,
                )
                continue
            if album_tracks_have_positions(provider_tracks):
                return provider_tracks
        return None

    async def _musicbrainz_album_evidence(
        self, base_album: Album, compare_album: Album
    ) -> AlbumMatchEvidence:
        """
        Return album match evidence from MusicBrainz release identity, or abstain.

        A barcode that resolves unambiguously to a single specific MusicBrainz release on
        both albums is strong positive evidence; barcodes belonging to entirely different
        release groups are negative. A barcode resolving to several releases, a shared
        release group alone, an unresolved barcode or a lookup failure abstains
        (INSUFFICIENT) rather than guessing.
        """
        base_barcodes = _canonical_album_barcodes(base_album)
        compare_barcodes = _canonical_album_barcodes(compare_album)
        if not base_barcodes or not compare_barcodes:
            return AlbumMatchEvidence.INSUFFICIENT
        musicbrainz = self.mass.metadata.musicbrainz
        if musicbrainz is None:
            return AlbumMatchEvidence.INSUFFICIENT
        releases_by_barcode: dict[str, list[MusicBrainzBarcodeRelease]] = {}
        try:
            for barcode in sorted(base_barcodes | compare_barcodes):
                releases_by_barcode[barcode] = await musicbrainz.get_releases_by_barcode(barcode)
        except _MUSICBRAINZ_LOOKUP_ERRORS as err:
            self.logger.debug(
                "MusicBrainz barcode lookup failed while matching album %s: %s",
                base_album.name,
                err,
            )
            return AlbumMatchEvidence.INSUFFICIENT
        base_release_ids = _unambiguous_release_ids(base_barcodes, releases_by_barcode)
        compare_release_ids = _unambiguous_release_ids(compare_barcodes, releases_by_barcode)
        if base_release_ids & compare_release_ids:
            # both albums carry a barcode that names the same single specific release
            return AlbumMatchEvidence.MATCH
        if not all(releases_by_barcode[barcode] for barcode in base_barcodes | compare_barcodes):
            # an unresolved barcode leaves the release-group sets incomplete, so a disjoint
            # comparison could wrongly reject regional equivalents: abstain instead
            return AlbumMatchEvidence.INSUFFICIENT
        base_group_ids = _release_group_ids(base_barcodes, releases_by_barcode)
        compare_group_ids = _release_group_ids(compare_barcodes, releases_by_barcode)
        if base_group_ids.isdisjoint(compare_group_ids):
            # the barcodes belong to entirely different release groups: different albums
            return AlbumMatchEvidence.NO_MATCH
        # a shared release group alone (or an ambiguous barcode) never identifies an edition
        return AlbumMatchEvidence.INSUFFICIENT

    async def _set_album_artists(
        self,
        db_id: int,
        artists: Iterable[Artist | ItemMapping],
        overwrite: bool = False,
    ) -> None:
        """
        Store Album Artists.

        An empty set of artists never clears the stored rows: an album that lost its
        artists disappears from their discography and is skipped by provider matching.
        """
        await self._set_main_artists(DB_TABLE_ALBUM_ARTISTS, "album_id", db_id, artists, overwrite)

    async def _signal_listen_later_change(self, db_id: int) -> None:
        """
        Re-read the album and announce the change, mirroring _set_flag_columns.

        The shelf write lands in an association table rather than on the item row, so
        it cannot go through _set_flag_columns — but the same re-read / signal_event
        contract has to hold, or the Discover row never learns the shelf changed.

        :param db_id: Library album item_id (database id) that was just written.
        """
        library_item = await self.get_library_item(db_id)
        self.mass.signal_event(EventType.MEDIA_ITEM_UPDATED, library_item.uri, library_item)

    async def _merge_library_item_references(self, target_id: int, source_id: int) -> None:
        """Move every user's listen-later entry for the merged album onto the target."""
        await self.mass.music.database.execute_write(
            f"INSERT OR IGNORE INTO {DB_TABLE_ALBUM_LISTEN_LATER}(item_id, userid, added_at) "
            f"SELECT :target_id, userid, added_at FROM {DB_TABLE_ALBUM_LISTEN_LATER} "
            "WHERE item_id = :source_id",
            {"target_id": target_id, "source_id": source_id},
        )
        await self.mass.music.database.delete(DB_TABLE_ALBUM_LISTEN_LATER, {"item_id": source_id})

    async def _set_album_track(self, db_id: int, db_track_id: int, track: Track) -> None:
        """Store Album Track info."""
        # write (or update) record in album_tracks table
        await self.mass.music.database.insert_or_replace(
            DB_TABLE_ALBUM_TRACKS,
            {
                "album_id": db_id,
                "track_id": db_track_id,
                "track_number": track.track_number,
                "disc_number": track.disc_number,
                "disc_subtitle": track.disc_subtitle,
            },
        )

    async def _sync_details_query_parts(
        self, provider_mappings: Iterable[ProviderMapping]
    ) -> tuple[str, str, dict[str, Any]]:
        """Return extra (columns, joins, params) for the albums sync-details query."""
        # the sync loop needs the listen-later flag plus the review/DR metadata to
        # decide whether anything actually changed, without hydrating a full Album
        # household-wide EXISTS, not the calling user's shelf: the sync loop runs as a
        # background task with no calling user, and the demotion it drives takes the
        # album off *everyone's* shelf. A per-user read here would always be False and
        # the demotion would never fire.
        extra_columns = f"""
            , EXISTS(SELECT 1 FROM {DB_TABLE_ALBUM_LISTEN_LATER}
                WHERE item_id = {DB_TABLE_ALBUMS}.item_id) AS listen_later
            , json_extract({DB_TABLE_ALBUMS}.metadata, '$.critical_reception')
                AS critical_reception
            , {_DR_JSON} AS dynamic_range
        """
        return extra_columns, "", {}

    def _parse_sync_details_row(self, db_row: Mapping[str, Any]) -> AlbumSyncDetails:
        """Parse a raw sync-details db row into an AlbumSyncDetails object."""
        raw_cr = db_row["critical_reception"]
        return AlbumSyncDetails(
            item_id=db_row["item_id"],
            date_added=datetime.fromtimestamp(db_row["timestamp_added"], tz=UTC),
            provider_mappings=self._parse_sync_details_mappings(db_row),
            images=self._parse_sync_details_images(db_row),
            rating=db_row["rating"],
            listen_later=bool(db_row["listen_later"]),
            critical_reception=CriticalReception.from_dict(json_loads(raw_cr)) if raw_cr else None,
            dynamic_range=db_row["dynamic_range"],
        )

    @staticmethod
    def _library_filter_parts(  # noqa: PLR0913
        query_params: dict[str, Any],
        album_types: list[AlbumType] | None,
        *,
        listen_later: bool | None = None,
        dr_buckets: list[str] | None = None,
        amg_ratings: list[float | int] | None = None,
        amg_favorite: bool | None = None,
        amg_accolades: list[str] | None = None,
        amg_untagged: bool | None = None,
        tps_ratings: list[float | int] | None = None,
        tps_favorite: bool | None = None,
        tps_accolades: list[str] | None = None,
        tps_untagged: bool | None = None,
        match_mode: str = "all",
    ) -> list[str]:
        """Return the WHERE conditions of the album-specific library listing filters."""
        query_parts: list[str] = []
        _apply_album_specific_filters(
            query_parts=query_parts,
            query_params=query_params,
            album_types=album_types,
            listen_later=listen_later,
            dr_buckets=dr_buckets,
            amg_ratings=amg_ratings,
            amg_favorite=amg_favorite,
            amg_accolades=amg_accolades,
            amg_untagged=amg_untagged,
            tps_ratings=tps_ratings,
            tps_favorite=tps_favorite,
            tps_accolades=tps_accolades,
            tps_untagged=tps_untagged,
            match_mode=match_mode,
        )
        return query_parts

    def _get_sort_sql(self, field: SortField, direction: SortDirection | None) -> str:
        """
        Return the ORDER BY clause for a sort field, ARTIST_NAME through the artists join.

        The fork's own fields (DR, AMG_RATING, ...) are the extra_sort_keys of the same
        name: "<field>" ascending, "<field>_desc" descending.
        """
        if field == SortField.ARTIST_NAME:
            if direction == SortDirection.DESC:
                return "artists.search_name DESC, year DESC"
            return "artists.search_name ASC, year DESC"
        if field.value in self.extra_sort_keys:
            direction = direction or get_default_direction(field)
            asc = direction == SortDirection.ASC
            return self.extra_sort_keys[field.value if asc else f"{field.value}_desc"]
        return super()._get_sort_sql(field, direction)

    def _parse_summary_row(
        self, db_row: Mapping[str, Any], hidden_sources: set[str]
    ) -> AlbumSummary:
        """Parse a raw summary db row into an AlbumSummary object."""
        item = cast("AlbumSummary", super()._parse_summary_row(db_row, hidden_sources))
        item.version = db_row["version"] or ""
        item.year = db_row["year"]
        item.album_type = AlbumType(db_row["album_type"])
        item.artists = self._parse_summary_artist_mappings(db_row)
        # listen_later is an enhanced-branch column and summary rows are built
        # field-by-field rather than via _parse_db_row, so it has to be carried
        # across explicitly - otherwise every list view (summary=True is the
        # default) would report the flag as unset.
        item.listen_later = bool(db_row["listen_later"])
        item.listen_later_added_at = db_row["listen_later_added_at"]
        # The slim metadata built by the (final) base helper carries only the thumb,
        # so the DR value and review data the list view renders have to be attached
        # here or every summary row would come back without them.
        if raw_cr := db_row["critical_reception"]:
            item.metadata.critical_reception = CriticalReception.from_dict(json_loads(raw_cr))
        item.metadata.dynamic_range = db_row["dynamic_range"]
        return item


def _copy_available(album: Album, copy: ProviderMapping) -> bool:
    """Return whether a library album's copy on a provider is not marked unavailable."""
    return any(
        mapping.available
        for mapping in album.provider_mappings
        if (mapping.provider_instance, mapping.item_id) == (copy.provider_instance, copy.item_id)
    )


def _canonical_album_barcodes(album: Album) -> set[str]:
    """Return an album's valid barcodes in canonical UPC form."""
    return {
        barcode_to_upc(value)
        for external_id_type, value in album.external_ids
        if external_id_type == ExternalID.BARCODE and is_valid_barcode(value)
    }


def _is_findable_edition(
    release: MusicBrainzBarcodeRelease, services: set[str], barcode_lookup: bool
) -> bool:
    """
    Return whether the user's music services can be asked for an edition, by link or by barcode.

    :param release: The edition as the release group browse lists it.
    :param services: The domains of the music services the user may see.
    :param barcode_lookup: Whether any of the user's music services looks albums up by barcode.
    """
    if _linked_services(relation_urls(release.relations)) & services:
        return True
    return barcode_lookup and release.barcode is not None and is_valid_barcode(release.barcode)


def _linked_services(urls: Iterable[str]) -> set[str]:
    """Return the domains of the music services the links of a release point to as an album."""
    return {service for url in urls if (service := share_url_provider(url, MediaType.ALBUM))}


def _streaming_edition_rank(
    edition: MusicBrainzReleaseLinks, services: set[str]
) -> tuple[bool, bool, bool, bool, str]:
    """
    Return the sort key ranking a group's official editions, the one the user's services carry first.

    :param edition: The edition with its links.
    :param services: The domains of the music services the user may see.
    """
    linked = _linked_services(edition.urls)
    return (
        not linked & services,
        not edition.digital,
        not linked,
        edition.country not in ("XW", "XE"),
        edition.date or "9999",
    )


def _unambiguous_release_ids(
    barcodes: set[str], releases_by_barcode: dict[str, list[MusicBrainzBarcodeRelease]]
) -> set[str]:
    """Return release ids that at least one of the barcodes resolves to unambiguously."""
    release_ids: set[str] = set()
    for barcode in barcodes:
        resolved = {release.id for release in releases_by_barcode.get(barcode, [])}
        # only a barcode that maps to exactly one specific release is trustworthy evidence
        if len(resolved) == 1:
            release_ids |= resolved
    return release_ids


def _release_group_ids(
    barcodes: set[str], releases_by_barcode: dict[str, list[MusicBrainzBarcodeRelease]]
) -> set[str]:
    """Return every release-group id the barcodes resolve to."""
    return {
        release.release_group.id
        for barcode in barcodes
        for release in releases_by_barcode.get(barcode, [])
    }


def _release_tracks(release: MusicBrainzRelease) -> list[MusicBrainzTrack]:
    """Return the tracks of a release across its mediums, in order."""
    return [
        track
        for medium in sorted(release.media, key=lambda medium: medium.position)
        for track in medium.tracks
    ]


def _recording_isrcs(recording: MusicBrainzRecording) -> set[str]:
    """Return a MusicBrainz recording's valid ISRCs in canonical form."""
    return {
        normalize_external_id(ExternalID.ISRC, x) for x in recording.isrcs or [] if is_valid_isrc(x)
    }


def _recording_matches_track(release_track: MusicBrainzTrack, track: Track) -> bool:
    """Return whether a release track's recording is the given library track, by title or ISRC."""
    recording = release_track.recording
    if recording is None or _lengths_agree(release_track, track) is False:
        return False
    # a streaming title may name only the movement ("I. Allegro con brio") where MusicBrainz
    # names the work as well, so a shared ISRC identifies the recording too
    return compare_strings(recording.title, track.name, strict=False) or bool(
        _recording_isrcs(recording) & _isrcs(track)
    )


async def _linked_albums(release: MusicBrainzRelease) -> set[tuple[str, str]]:
    """Return the (provider domain, album id) pairs of the streaming albums a release links to."""
    linked: set[tuple[str, str]] = set()
    for url in relation_urls(release.relations):
        if not url.startswith(("http://", "https://")):
            continue
        with contextlib.suppress(InvalidProviderURI, InvalidProviderID):
            media_type, domain, item_id = await parse_uri(url, validate_id=True)
            if media_type == MediaType.ALBUM:
                linked.add((domain, item_id))
    return linked


def _lengths_agree(release_track: MusicBrainzTrack, track: Track) -> bool | None:
    """Return whether a release track's length is a library track's, None when one is unknown."""
    # the length on the release can differ from the recording's, as on a remaster
    length = release_track.length or (release_track.recording and release_track.recording.length)
    if not length or not track.duration:
        return None
    return abs(length / 1000 - track.duration) <= _TRACK_DURATION_TOLERANCE


def _numbered_from_one(tracks: Sequence[Track]) -> bool:
    """Return whether tracks sorted by disc and number are numbered 1 to n on each disc."""
    for _, disc_tracks in groupby(tracks, key=lambda x: x.disc_number or 1):
        numbers = [x.track_number for x in disc_tracks]
        if numbers != list(range(1, len(numbers) + 1)):
            return False
    return True


def _matching_provider_track(db_track: Track, provider_tracks: Sequence[Track]) -> Track | None:
    """Return the provider track that is the given library track: by ISRC, else by position."""
    isrcs = _isrcs(db_track)
    if isrcs:
        # an ISRC is occasionally reused, so the durations must agree as well
        for provider_track in provider_tracks:
            if isrcs & _isrcs(provider_track) and _durations_agree(db_track, provider_track):
                return provider_track
    if not db_track.track_number:
        return None
    # a digital release stores its single disc as disc 0 or 1
    position = (db_track.disc_number or 1, db_track.track_number)
    for provider_track in provider_tracks:
        if db_track.metadata.explicit and provider_track.metadata.explicit is False:
            # the same song on the clean edition; the other way around the services
            # disagree too often on what is explicit to tell the editions apart
            continue
        if (
            (provider_track.disc_number or 1, provider_track.track_number) == position
            and compare_strings(provider_track.name, db_track.name, strict=False)
            and _durations_agree(db_track, provider_track)
        ):
            return provider_track
    return None


def _durations_agree(track: Track, other: Track) -> bool:
    """Return whether two tracks' durations are within tolerance, an unknown duration passing."""
    if not track.duration or not other.duration:
        return True
    return abs(track.duration - other.duration) <= _TRACK_DURATION_TOLERANCE


def _isrcs(track: Track) -> set[str]:
    """Return a track's valid ISRCs in canonical form."""
    return {
        normalize_external_id(ExternalID.ISRC, value)
        for id_type, value in track.external_ids
        if id_type == ExternalID.ISRC and is_valid_isrc(value)
    }
