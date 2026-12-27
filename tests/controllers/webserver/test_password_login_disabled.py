"""Fork (HW-250): identity-provider-only mode hides and refuses password sign-in."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from music_assistant_models.auth import UserRole

from music_assistant.constants import CONF_DISABLE_PASSWORD_LOGIN

from .test_auth_provider import (
    INSTANCE_ID,
    IdentityAuthProvider,
    UnavailableAuthProvider,
    _conf,
    _identity,
    _manifest,
    idp,
    mass_auth,
)

__all__ = ["idp", "mass_auth"]

if TYPE_CHECKING:
    from music_assistant_models.auth import User

    from music_assistant.controllers.webserver.auth import AuthenticationManager

CREDENTIALS = {"username": "boss", "password": "local-test-password"}


@pytest.fixture
async def auth(idp: IdentityAuthProvider) -> AuthenticationManager:
    """Return an auth manager in identity-provider-only mode whose administrator is linked."""
    manager = idp.mass.webserver.auth
    admin = await _create_admin(manager)
    await manager.identities.add_identity(admin.user_id, INSTANCE_ID, _identity("sub-admin"))
    _disable_passwords(manager, disabled=True)
    return manager


async def test_password_sign_in_works_by_default(auth: AuthenticationManager) -> None:
    """Without the option both ways in are offered (upstream)."""
    _disable_passwords(auth, disabled=False)
    assert await _provider_ids(auth) == ["builtin", "idp"]
    assert (await auth.authenticate_with_credentials("builtin", CREDENTIALS)).success


async def test_option_hides_and_refuses_password_sign_in(auth: AuthenticationManager) -> None:
    """The option drops builtin from the listing and refuses a correct password."""
    assert await _provider_ids(auth) == ["idp"]
    result = await auth.authenticate_with_credentials("builtin", CREDENTIALS)
    assert not result.success
    assert result.user is None
    assert result.error == "Password sign-in is disabled"


async def test_no_effect_while_the_identity_provider_is_unavailable(
    auth: AuthenticationManager,
) -> None:
    """An identity provider that is down or removed never leaves the server without a way in."""
    provider = UnavailableAuthProvider(auth.mass, _manifest(), _conf())
    provider.available = True
    auth.mass._providers[INSTANCE_ID] = provider
    assert await _provider_ids(auth) == ["builtin"]
    assert (await auth.authenticate_with_credentials("builtin", CREDENTIALS)).success

    auth.mass._providers.pop(INSTANCE_ID)
    assert (await auth.authenticate_with_credentials("builtin", CREDENTIALS)).success


async def test_no_effect_until_an_administrator_is_linked(idp: IdentityAuthProvider) -> None:
    """A user's link is not enough: an administrator never gets one by email address."""
    auth = idp.mass.webserver.auth
    await _create_admin(auth)
    user = await auth.create_user("someone", role=UserRole.USER)
    await auth.identities.add_identity(user.user_id, INSTANCE_ID, _identity("sub-admin"))
    _disable_passwords(auth, disabled=True)
    assert await _provider_ids(auth) == ["builtin", "idp"]
    assert (await auth.authenticate_with_credentials("builtin", CREDENTIALS)).success


async def _create_admin(auth: AuthenticationManager) -> User:
    """Create an administrator that has a password."""
    builtin = auth.login_providers["builtin"]
    return await builtin.create_user_with_password(  # type: ignore[attr-defined,no-any-return]
        CREDENTIALS["username"], CREDENTIALS["password"], role=UserRole.ADMIN
    )


def _disable_passwords(auth: AuthenticationManager, *, disabled: bool) -> None:
    """Set the option in the webserver configuration."""
    auth.webserver.config.values[CONF_DISABLE_PASSWORD_LOGIN].value = disabled


async def _provider_ids(auth: AuthenticationManager) -> list[str]:
    """Return the ids of the sign-in methods offered to clients."""
    return [entry["provider_id"] for entry in await auth.get_login_providers()]
