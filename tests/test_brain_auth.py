from __future__ import annotations

import importlib
import unittest

from pipeline import brain_auth


class BrainAuthTests(unittest.TestCase):
    def tearDown(self) -> None:
        brain_auth.clear_login()

    def test_login_survives_module_reload_and_can_be_cleared(self):
        session = object()
        brain_auth._remember(brain_auth.BrainLogin(session, "test@example.invalid"))
        self.assertIs(brain_auth.current_login().session, session)
        importlib.reload(brain_auth)
        self.assertIs(brain_auth.current_login().session, session)
        brain_auth.clear_login()
        self.assertIsNone(brain_auth.current_login())


if __name__ == "__main__":
    unittest.main()
