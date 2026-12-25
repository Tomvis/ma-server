"""Constants for the music controller."""

from __future__ import annotations

from typing import Final

from music_assistant_models.enums import MediaType, SortDirection, SortField

CONF_RESET_DB = "reset_db"
DEFAULT_SYNC_INTERVAL = 12 * 60  # default sync interval in minutes
# the playlog stores whole seconds, so closer resume positions count as unchanged
RESUME_POSITION_TOLERANCE_SECONDS: Final[int] = 2

# kinds of item that are never stored in the library: audio sources and sound effects are
# live provider content, and of a podcast only the podcast itself is stored, not its episodes
NON_LIBRARY_MEDIA_TYPES: Final[tuple[MediaType, ...]] = (
    MediaType.AUDIO_SOURCE,
    MediaType.SOUND_EFFECT,
    MediaType.PODCAST_EPISODE,
)

CONF_SYNC_INTERVAL = "sync_interval"
CONF_DELETED_PROVIDERS = "deleted_providers"
CONF_KEEP_REMASTERS_APART: Final[str] = "keep_remasters_apart"
CONF_USE_GENRE_TAGS_AS_IS: Final[str] = "use_genre_tags_as_is"
# whether the genre library is still due to be rebuilt
CONF_GENRE_REBUILD_DUE: Final[str] = "genre_rebuild_due"
# setup_data key: the account a provider instance is bound to
CONF_BOUND_ACCOUNT_ID: Final[str] = "bound_account_id"

# 60, not 59: upstream took 59 for the playlist `access` column (owner + sharing),
# and this branch had already spent 59 on listen_later. A fork database is therefore
# stamped 59 while *lacking* upstream's column, and upstream's own step is gated at
# "prev_version <= 58" so it would never fire for it. Worse, the
# "prev_version not in (0, DB_SCHEMA_VERSION)" guard in database.py would skip
# migration entirely at 59, and every playlist read then fails on the missing
# "access" column. The <= 59 step in migrations.py backfills it.
#
# 61: the listen-later shelf moved off the `albums.listen_later` column and into the
# per-user `album_listen_later` association table. The <= 60 step creates that table
# and stops there: every shelf starts empty, by decision, because the old schema
# records only *that* an album was saved and never *who* saved it, so any attribution
# would be a guess. The retired columns are kept as the record of what was on the
# household shelf -- see the <= 60 step in migrations.py for how to read one back.
#
# 62: upstream took 60 for its own step (dropping the bogus "None" provider mappings)
# and gated it at "prev_version <= 59". This branch was already stamped 61, so that
# gate can never fire for a fork database and the bogus mappings would survive
# forever. The catch-up step in migrations.py is therefore widened to "<= 61" and the
# version moved to 62 so every fork database is re-migrated exactly once.
#
# 63: upstream took 61 for its own step (favorites move from a column on every media
# table to the per-user favorites table) and gated it at "prev_version <= 60". This
# branch was already stamped 62, so that gate can never fire for a fork database. The
# step in migrations.py is widened to "<= 62" and the version moved to 63.
#
# 64: upstream took 62 for its own step (dropping the playlist collages the metadata
# controller drew, and the generated art on the builtin system playlists) and gated it
# at "prev_version <= 61". This branch was already stamped 63, so that gate can never
# fire for a fork database. The step in migrations.py is widened to "<= 63" and the
# version moved to 64.
#
# 65: upstream took 63 for its own step (dropping images with an empty path, which
# resolve to one shared picture per provider) and gated it at "prev_version <= 62".
# This branch was already stamped 64, so that gate can never fire for a fork database.
# The step in migrations.py is widened to "<= 64".
#
# 66: upstream took 64 for its own step (moving the audio analysis tables out of
# library.db into audio_analysis.db) and gated it at "prev_version <= 63". Widened to
# "<= 65" for the same reason, and the version moved to 66.
#
# 67: upstream took 65 for its own step (moving misplaced aliases off the default
# classical genre) and gated it at "prev_version <= 64". Widened to "<= 66" for the
# same reason, and the version moved to 67.
#
# 68: upstream took 66 (playlog split into media_progress + play_history) and 67
# (radios.is_endless), gated at "prev_version <= 65" and "<= 66". This branch was
# already stamped 67, so both are widened to "<= 67" and the version moved to 68.
#
# 69: upstream took 68 (audiobookshelf image urls lose their api token), gated at
# "prev_version <= 67". This branch was already stamped 68, so it is widened to "<= 68"
# and the version moved to 69.
#
# 70: upstream took 69 (more misplaced aliases off the default classical genre), gated at
# "prev_version <= 68". This branch was already stamped 69, so it is widened to "<= 69"
# and the version moved to 70.
#
# 71: upstream took 70 (Apple Music radio stations move from playlists to radios), gated
# at "prev_version <= 69". This branch was already stamped 70, so it is widened to "<= 70"
# and the version moved to 71.
#
# 72: upstream took 71 (play-history indexes replaced by one covering index), gated at
# "prev_version <= 70". This branch was already stamped 71, so it is widened to "<= 71"
# and the version moved to 72.
#
# 73: upstream took 72 (opensubsonic artist/album images hosted on external sites are
# dropped), gated at "prev_version <= 71". This branch was already stamped 72, so it is
# widened to "<= 72" and the version moved to 73.
#
# 74: upstream took 73 (the old name_nocase_idx indexes are dropped; startup creates
# search_name_idx instead), gated at "prev_version <= 72". This branch was already
# stamped 73, so it is widened to "<= 73" and the version moved to 74.
#
# 75: upstream took 74 (media_progress.podcast_item_id), gated at "prev_version <= 73".
# This branch was already stamped 74, so it is widened to "<= 74" and the version moved
# to 75.
#
# 76: upstream took 75 (album_tracks.disc_subtitle), gated at "prev_version <= 74".
# This branch was already stamped 75, so it is widened to "<= 75" and the version moved
# to 76.
#
# 77: upstream took 76 (lossless audio format stored on Spotify mappings), gated at
# "prev_version <= 75". This branch was already stamped 76, so it is widened to "<= 76"
# and the version moved to 77.
#
# 78: upstream took 77 (play_history.duration), gated at "prev_version <= 76". This branch
# was already stamped 77, so it is widened to "<= 77" and the version moved to 78.
DB_SCHEMA_VERSION: Final[int] = 78
# headroom kept free on top of what moving the audio analysis out of library.db writes
DB_FREE_SPACE_MARGIN: Final[int] = 100 * 1024 * 1024

# tracks longer that this will not be included in radio mode
RADIO_TRACK_MAX_DURATION_SECS: Final[int] = 20 * 60
DYNAMIC_RADIO_BASE_SAMPLE_SIZE: Final[int] = 5
DYNAMIC_RADIO_DYNAMIC_TARGET: Final[int] = 25
# similar tracks the random walk from a single track seed collects before it stops; it takes
# several hops to reach, so the batches of that seed vary
DYNAMIC_RADIO_WALK_TARGET: Final[int] = 50

CACHE_CATEGORY_SEARCH_RESULTS: Final[int] = 10
# the listings assembled from the providers (the tracks of an album, ...), kept as a whole
CACHE_CATEGORY_LISTINGS: Final[int] = 11
# which item on a music service an external id (a MusicBrainz id, ISRC or barcode) was found as
CACHE_CATEGORY_EXTERNAL_IDS: Final[int] = 12
# how long that item is handed out without looking the external id up again
EXTERNAL_ID_CACHE_EXPIRATION: Final[int] = 7 * 24 * 3600
# the form in which an item known only by an external id was listed, before it is looked up
CACHE_CATEGORY_LISTED_EXTERNAL_ITEMS: Final[int] = 13
# how long that form is kept for a client that names the item by its uri alone
LISTED_EXTERNAL_ITEM_CACHE_EXPIRATION: Final[int] = 30 * 24 * 3600
# the albums a streaming service was found not to have a playable copy of
CACHE_CATEGORY_MISSING_ALBUM_COPIES: Final[int] = 14
# how long that service is not searched again for the album
MISSING_ALBUM_COPY_CACHE_EXPIRATION: Final[int] = 7 * 24 * 3600
# how long an assembled listing is served without asking the providers again
LISTING_CACHE_EXPIRATION: Final[int] = 15 * 60
# how many next pages one request for a page of a listing may fetch from its source, so a page
# that the filters empty does not end the scrolling early
MAX_LISTING_EXTENSIONS: Final[int] = 2
# a browse folder can show what is live right now, so it is kept just long enough to page
# through it
BROWSE_CACHE_EXPIRATION: Final[int] = 2 * 60
# how many similar artists or tracks the providers are asked for, the size of such a listing
SIMILAR_ITEMS_LIMIT: Final[int] = 25
# how many results a provider search for a match returns: a match is among the best hits,
# and a deeper search costs a provider that pages its search (such as Spotify) more requests
MATCH_SEARCH_LIMIT: Final[int] = 10
# how many of an artist's tracks, and of its albums, are searched for to match the artist
MATCH_REFERENCE_LIMIT: Final[int] = 10

# max time to wait for a single provider's search results before
# contributing empty results for it, so one slow provider can never block
# the whole search; the provider search itself continues in the background
# so its result is cached and available for a next search request
SEARCH_PROVIDER_SOFT_TIMEOUT: Final[int] = 8
# absolute max time a (background) provider search may run,
# rate limited providers can be very slow to respond
SEARCH_PROVIDER_HARD_TIMEOUT: Final[int] = 120
# how long to cache raw per-provider search results; streaming catalogs barely
# change so they can be cached a lot longer than local providers where the
# user may add or change content at any time
SEARCH_CACHE_EXPIRATION_STREAMING_PROVIDER: Final[int] = 24 * 3600
SEARCH_CACHE_EXPIRATION_LOCAL_PROVIDER: Final[int] = 900
# how long to cache combined search results (fast path for repeated searches)
SEARCH_CACHE_EXPIRATION_COMBINED: Final[int] = 600

# max time to wait for a single recommendation row's item fetch before skipping
# the row, so one slow provider row can never block an items request
RECOMMENDATIONS_ITEMS_TIMEOUT: Final[int] = 30

# max time to wait for a single provider's recommendation rows; rows are
# contractually fast (no live backend calls) so a short timeout suffices
RECOMMENDATIONS_ROWS_TIMEOUT: Final[int] = 5

# Budget for grafting library album metadata onto provider row items. Deliberately
# short and non-fatal: when it expires the row is still served, just without badges.
RECOMMENDATIONS_ENRICH_TIMEOUT: Final[int] = 5

# browse scheme under which every recommendation row can be opened in full
RECOMMENDATIONS_BROWSE_SCHEME: Final[str] = "discover"

# browse scheme of the folder that holds the live sources
LIVE_SOURCES_BROWSE_SCHEME: Final[str] = "live_sources"
PROVIDER_GROUP_BROWSE_PREFIX: Final[str] = "browse_group--"

# max items a library recommendation row returns when browsed in full,
# instead of the handful its Discover row shows
RECOMMENDATIONS_BROWSE_LIMIT: Final[int] = 500

# how long after a provider is loaded its library sync runs for the first time,
# leaving the rest of the startup work room to settle first
INITIAL_SYNC_DELAY: Final[int] = 10

DATABASE_CLEANUP_TASK_ID: Final[str] = "music_database_cleanup"
PROVIDER_MAPPING_CORRECTION_TASK_ID: Final[str] = "music_provider_mapping_correction"
MUSIC_SYNC_COMPLETION_CHECK_TASK_ID: Final[str] = "music_sync_completion_check"
TRACK_RECONCILIATION_TASK_ID: Final[str] = "music_track_reconciliation"
UNAVAILABLE_MAPPING_CHECK_TASK_ID: Final[str] = "music_unavailable_mapping_check"

# number of duplicate track candidate pairs examined per reconciliation run
TRACK_RECONCILIATION_BATCH_SIZE: Final[int] = 100

# where the duplicate track walk left off, stored so a restart resumes instead of starting
# over: the pair last examined as [item_id, item_id], or an empty list once the walk has
# reached the end of the library
CONF_TRACK_RECONCILIATION_CURSOR: Final[str] = "track_reconciliation_cursor"
# whether a sync has added content that the walk still owes another pass
CONF_TRACK_RECONCILIATION_RESCAN_DUE: Final[str] = "track_reconciliation_rescan_due"
# max difference in seconds between two track durations to still consider them the same
# recording; matches the widest duration window compare_track is willing to accept
TRACK_RECONCILIATION_MAX_DURATION_DELTA: Final[int] = 8

# ORDER BY expression per sort field, with `{prefix}` standing for the "<table>." qualifier
# of the columns (empty when the listing is a derived query). ARTIST_NAME joins another table,
# so the media controllers that offer it render it themselves.
BASE_SORT_FIELD_SQL: Final[dict[SortField, str]] = {
    SortField.NAME: "{prefix}search_name",
    SortField.SORT_NAME: "{prefix}search_sort_name",
    SortField.TIMESTAMP_ADDED: "{prefix}timestamp_added",
    SortField.TIMESTAMP_MODIFIED: "{prefix}timestamp_modified",
    SortField.LAST_PLAYED: "{prefix}last_played",
    SortField.PLAY_COUNT: "{prefix}play_count",
    SortField.DURATION: "{prefix}duration",
    SortField.YEAR: "{prefix}year",
    SortField.POSITION: "{prefix}position",
    SortField.RANDOM: "RANDOM()",
    # least played first, shuffled within equal play counts
    SortField.RANDOM_PLAY_COUNT: "COALESCE({prefix}play_count, 0), RANDOM()",
}

# sort fields served from a random sample of the matching rows
RANDOM_SORT_FIELDS: Final[frozenset[SortField]] = frozenset(
    {SortField.RANDOM, SortField.RANDOM_PLAY_COUNT}
)

# the deprecated sort keys (order_by of the listings, sort_by of play requests) and the typed
# sort each one stands for
LEGACY_SORT_KEYS: Final[dict[str, tuple[SortField, SortDirection | None]]] = {
    "name": (SortField.NAME, SortDirection.ASC),
    "name_desc": (SortField.NAME, SortDirection.DESC),
    "duration": (SortField.DURATION, SortDirection.ASC),
    "duration_desc": (SortField.DURATION, SortDirection.DESC),
    "sort_name": (SortField.SORT_NAME, SortDirection.ASC),
    "sort_name_desc": (SortField.SORT_NAME, SortDirection.DESC),
    "timestamp_added": (SortField.TIMESTAMP_ADDED, SortDirection.ASC),
    "timestamp_added_desc": (SortField.TIMESTAMP_ADDED, SortDirection.DESC),
    "timestamp_modified": (SortField.TIMESTAMP_MODIFIED, SortDirection.ASC),
    "timestamp_modified_desc": (SortField.TIMESTAMP_MODIFIED, SortDirection.DESC),
    "last_played": (SortField.LAST_PLAYED, SortDirection.ASC),
    "last_played_desc": (SortField.LAST_PLAYED, SortDirection.DESC),
    "play_count": (SortField.PLAY_COUNT, SortDirection.ASC),
    "play_count_desc": (SortField.PLAY_COUNT, SortDirection.DESC),
    "year": (SortField.YEAR, SortDirection.ASC),
    "year_desc": (SortField.YEAR, SortDirection.DESC),
    "position": (SortField.POSITION, SortDirection.ASC),
    "position_desc": (SortField.POSITION, SortDirection.DESC),
    "artist_name": (SortField.ARTIST_NAME, SortDirection.ASC),
    "artist_name_desc": (SortField.ARTIST_NAME, SortDirection.DESC),
    "album_artist_name": (SortField.ARTIST_NAME, SortDirection.ASC),
    "album_artist_name_desc": (SortField.ARTIST_NAME, SortDirection.DESC),
    "track_artist_name": (SortField.ARTIST_NAME, SortDirection.ASC),
    "track_artist_name_desc": (SortField.ARTIST_NAME, SortDirection.DESC),
    # the album and playlist pages of the web frontend send these with a play request
    "artist": (SortField.ARTIST_NAME, SortDirection.ASC),
    "album": (SortField.ALBUM_NAME, SortDirection.ASC),
    "track_number": (SortField.TRACK_NUMBER, SortDirection.ASC),
    "favorite_timestamp": (SortField.FAVORITE_TIMESTAMP, SortDirection.ASC),
    "favorite_timestamp_desc": (SortField.FAVORITE_TIMESTAMP, SortDirection.DESC),
    # fork: the album-only sorts
    "dr": (SortField.DR, SortDirection.ASC),
    "dr_desc": (SortField.DR, SortDirection.DESC),
    "amg_rating": (SortField.AMG_RATING, SortDirection.ASC),
    "amg_rating_desc": (SortField.AMG_RATING, SortDirection.DESC),
    "tps_rating": (SortField.TPS_RATING, SortDirection.ASC),
    "tps_rating_desc": (SortField.TPS_RATING, SortDirection.DESC),
    "listen_later_added_at": (SortField.LISTEN_LATER_ADDED_AT, SortDirection.ASC),
    "listen_later_added_at_desc": (SortField.LISTEN_LATER_ADDED_AT, SortDirection.DESC),
    "random": (SortField.RANDOM, None),
    "random_play_count": (SortField.RANDOM_PLAY_COUNT, None),
}

# max number of library rows that may share one normalized title before the duplicate track
# walk skips that title. Pairing the rows of a title is quadratic in their count, and a title
# held by hundreds of rows is a generic one rather than a duplicate
TRACK_RECONCILIATION_MAX_TITLE_ROWS: Final[int] = 200
# Audio analysis rows are moved out of library.db in batches of this many rows, one
# transaction each.
AUDIO_ANALYSIS_MOVE_BATCH_SIZE: Final[int] = 5000
# Legacy analysis JSON rows are packed while they move, in cursor batches of this size, one
# transaction each; a fully analysed row is ~230 KB of JSON, so a batch is held in memory
# twice (decoded and packed) while it converts. Progress is logged once per this many rows.
AUDIO_ANALYSIS_PACK_BATCH_SIZE: Final[int] = 100
AUDIO_ANALYSIS_PACK_PROGRESS_ROWS: Final[int] = 2000
# a collapsed collection shows the covers of its first items with a thumb as a stack
COLLECTION_COVER_COUNT: Final[int] = 3
