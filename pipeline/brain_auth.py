"""In-memory WorldQuant BRAIN authentication for the local UI."""

from __future__ import annotations

from dataclasses import dataclass, field as dataclass_field
import sys
import threading
from types import ModuleType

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
@dataclass
class _LoginStore:
    login: BrainLogin | None = None
    lock: threading.Lock = dataclass_field(default_factory=threading.Lock)


# Keep the store outside Streamlit's cache and this module's globals. A browser
# refresh clears st.session_state, while a Streamlit code reload may replace a
# cached function. The private module survives both within the same process.
_STORE_MODULE = "_worldquant_brain_in_memory_login_store"


def _login_store() -> _LoginStore:
    holder = sys.modules.get(_STORE_MODULE)
    if holder is None:
        holder = ModuleType(_STORE_MODULE)
        holder.store = _LoginStore()
        holder = sys.modules.setdefault(_STORE_MODULE, holder)
    return holder.store


def current_login() -> BrainLogin | None:
    """Return the in-memory BRAIN login, if this app process still has one."""
    store = _login_store()
    with store.lock:
        return store.login


def clear_login() -> None:
    """Forget the in-memory login without persisting or logging its session."""
    store = _login_store()
    with store.lock:
        store.login = None


def _remember(login_state: BrainLogin) -> BrainLogin:
    store = _login_store()
    with store.lock:
        store.login = login_state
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
