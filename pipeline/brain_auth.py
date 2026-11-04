"""In-memory WorldQuant BRAIN authentication for the local UI."""

from __future__ import annotations

from dataclasses import dataclass
import threading

import ace_lib as ace


@dataclass
class BrainLogin:
    session: object
    email: str


@dataclass
class PendingBrainBiometric:
    session: object
    verification_url: str
    email: str


# Keep the authenticated HTTP session in the server process so a browser
# refresh/new Streamlit websocket can reuse it.  Never write this object (or
# its cookies) to the durable UI-state file.
_current_login: BrainLogin | None = None
_current_login_lock = threading.Lock()


def current_login() -> BrainLogin | None:
    """Return the in-memory BRAIN login, if this app process still has one."""
    with _current_login_lock:
        return _current_login


def clear_login() -> None:
    """Forget the in-memory login without persisting or logging its session."""
    global _current_login
    with _current_login_lock:
        _current_login = None


def _remember(login_state: BrainLogin) -> BrainLogin:
    global _current_login
    with _current_login_lock:
        _current_login = login_state
    return login_state


def login(email: str, password: str) -> BrainLogin:
    session = ace.start_session_with_credentials(email.strip(), password)
    timeout = ace.check_session_timeout(session)
    if timeout <= 0:
        raise RuntimeError("WorldQuant login returned an expired session.")
    return _remember(BrainLogin(session=session, email=email.strip()))


def finish_biometric(pending: PendingBrainBiometric) -> BrainLogin:
    response = pending.session.post(pending.verification_url)
    if response.status_code != 201:
        raise RuntimeError("Biometric verification is not complete yet. Finish it in the browser, then try again.")
    timeout = ace.check_session_timeout(pending.session)
    if timeout <= 0:
        raise RuntimeError("WorldQuant biometric verification returned an expired session.")
    return _remember(BrainLogin(session=pending.session, email=pending.email))
