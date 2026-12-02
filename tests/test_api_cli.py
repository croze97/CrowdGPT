"""The web entry point logs in from CLI credentials (crowd_web) and caps Api rounds (WEB-12).

Reuses the stubbed client import from test_coordinator_rejected: no torch, no GUI, no network.

    python -m unittest discover -s tests -v
"""
import argparse
import threading
import unittest
from unittest import mock

import crowd_web as cw
from test_coordinator_rejected import SERVER, _Events, _fast_sleep, client


def _args(**kw):
    base = {"anon": False, "token": None, "user": None, "password": None}
    return argparse.Namespace(**{**base, **kw})


class _FakeApi:
    def __init__(self):
        self.server_url = SERVER; self.auth_token = None; self.username = None
        self.emit = _Events(); self.start = mock.MagicMock()


class CliLogin(unittest.TestCase):
    def setUp(self):
        self.api = _FakeApi()
        self.do_login = mock.MagicMock(return_value=("tok-pw", None))

    def _login(self, env=None, saved=None, autostart=False, **kw):
        creds = cw.cli_credentials(_args(**kw), env or {})
        return cw.web_autologin(self.api, creds, saved, self.do_login, autostart=autostart)

    def _success(self):
        return [d for ev, d in self.api.emit.items if ev == "login_success"]

    def test_anon(self):
        self.assertTrue(self._login(anon=True, token="t", user="u", password="p"))
        self.assertIsNone(self.api.auth_token)
        self.assertEqual(self._success()[0]["username"], "anonymous")
        self.do_login.assert_not_called()

    def test_token_from_flag_or_env(self):
        self.assertTrue(self._login(token="tok-flag", user="u", password="p"))
        self.assertEqual(self.api.auth_token, "tok-flag")
        self.do_login.assert_not_called()
        self.api = _FakeApi()
        self.assertTrue(self._login(env={"CROWDGPT_TOKEN": "tok-env"}))
        self.assertEqual(self.api.auth_token, "tok-env")

    def test_user_and_password_from_flag_or_env(self):
        self.assertTrue(self._login(user="u", password="pw"))
        self.do_login.assert_called_once_with(SERVER, "u", "pw")
        self.assertEqual((self.api.auth_token, self.api.username), ("tok-pw", "u"))
        self.assertEqual(self._success()[0]["username"], "u")
        self.api = _FakeApi()
        self.assertTrue(self._login(env={"CROWDGPT_PASSWORD": "envpw"}, user="u"))
        self.assertEqual(self.do_login.call_args.args, (SERVER, "u", "envpw"))

    def test_failed_login_emits_error_and_does_not_start(self):
        self.do_login.return_value = (None, "invalid_credentials")
        self.assertFalse(self._login(autostart=True, user="u", password="bad"))
        self.assertIn(("login_error", {"code": "invalid_credentials"}), self.api.emit.items)
        self.assertEqual(self._success(), [])
        self.assertIsNone(self.api.auth_token)
        self.api.start.assert_not_called()

    def test_user_without_password_is_an_error(self):
        self.assertFalse(self._login(autostart=True, user="u"))
        self.assertIn(("login_error", {"code": "missing_password"}), self.api.emit.items)
        self.do_login.assert_not_called()
        self.api.start.assert_not_called()

    def test_saved_session_for_the_same_server(self):
        saved = {"token": "tok-saved", "username": "sam", "server": SERVER + "/"}
        self.assertTrue(self._login(saved=saved))
        self.assertEqual((self.api.auth_token, self.api.username), ("tok-saved", "sam"))

    def test_saved_session_for_another_server_is_ignored(self):
        saved = {"token": "tok-saved", "username": "sam", "server": "https://elsewhere"}
        self.assertFalse(self._login(saved=saved, autostart=True))
        self.assertIsNone(self.api.auth_token)
        self.assertEqual(self.api.emit.items, [])
        self.api.start.assert_not_called()

    def test_no_credentials_is_quiet(self):
        self.assertFalse(self._login(autostart=True))
        self.assertEqual(self.api.emit.items, [])
        self.api.start.assert_not_called()

    def test_autostart_starts_once_after_login(self):
        self.assertTrue(self._login(autostart=True, token="t"))
        self.api.start.assert_called_once_with()
        self.api = _FakeApi()
        self.assertTrue(self._login(token="t"))
        self.api.start.assert_not_called()

    def test_cli_credentials_are_not_saved(self):
        with mock.patch.object(client, "_save_auth_token") as save:
            for kw in ({"token": "t"}, {"user": "u", "password": "p"}, {"anon": True}):
                with self.subTest(kw=kw):
                    self.api = _FakeApi()
                    self._login(**kw)
        save.assert_not_called()


class RoundCap(unittest.TestCase):
    SAFETY = 6  # a regression fails instead of looping forever

    def setUp(self):
        self.api = client.Api()
        self.api.emit = self.events = _Events()
        self.api.stop_event = threading.Event()
        self.api.auth_token = "tok"; self.api.server_url = SERVER
        self.api.selected_gpu = None
        self.api.selected_backend = "cpu"; self.api.vram_gb = 0.0
        self.api._check_updates_between_rounds = mock.MagicMock()
        p = mock.patch.multiple(client, _do_backend_setup=mock.DEFAULT, apply_vram_override=mock.DEFAULT,
                                _gpu_preflight=mock.DEFAULT)
        self.patched = p.start(); self.addCleanup(p.stop)
        self.patched["_gpu_preflight"].return_value = True
        p = mock.patch.object(client.time, "sleep", side_effect=_fast_sleep(self.api.stop_event))
        p.start(); self.addCleanup(p.stop)
        self.rounds = 0

    def _run(self, fail=False):
        def round_fn(*_a, **_k):
            self.rounds += 1
            if self.rounds >= self.SAFETY: self.api.stop_event.set()
            if fail: raise RuntimeError("boom")
        with mock.patch.object(client, "run_single_round_wrapper", side_effect=round_fn):
            self.api._rs()

    def test_stops_after_max_rounds(self):
        self.api.max_rounds = 2
        self._run()
        self.assertEqual(self.rounds, 2)
        self.assertTrue(any("Reached 2 rounds" in line for line in self.events.logs()), self.events.logs())
        self.assertEqual(self.events.items[-2], ("status", "idle"))

    def test_failed_rounds_count_too(self):
        self.api.max_rounds = 2
        self._run(fail=True)
        self.assertEqual(self.rounds, 2)

    def test_zero_means_no_cap(self):
        self._run()  # no max_rounds set: the class default applies
        self.assertEqual(self.rounds, self.SAFETY)

    def test_hardware_changes_apply_at_next_attempt(self):
        self.api.max_rounds = 2

        def attempt(*_args):
            if self.api.selected_backend == "cpu":
                self.api.set_backend("cuda")
                self.api.set_gpu(1)
                self.api.set_vram(6.5)
                self.assertFalse(self.api.stop_event.is_set())
            return True

        self.api._backend_file = mock.Mock()
        self.api._vram_file = mock.Mock()
        with mock.patch.multiple(client, _save_saved_gpu_idx=mock.DEFAULT, probe_backends_async=mock.DEFAULT), \
             mock.patch.object(client, "run_single_round_wrapper", side_effect=attempt):
            self.api._rs()
        calls = self.patched["_do_backend_setup"].call_args_list
        self.assertEqual([call.args[:2] for call in calls], [("cpu", 0.0), ("cuda", 6.5)])
        self.assertEqual(calls[-1].kwargs["gpu_index"], 1)

    def test_new_hardware_notice_survives_setup_for_previous_selection(self):
        self.api.max_rounds = 2
        self.api.selected_backend = "auto"
        self.api.thread = mock.Mock()
        self.api._backend_file = mock.Mock()
        self.api.get_backends = mock.Mock()
        configured = []
        attempts = []

        def setup(backend, *_args, **_kwargs):
            configured.append(backend)
            if backend == "auto":
                self.api.set_backend("cpu")

        def attempt(*_args):
            notice = [data for event, data in self.events.items if event == "hardware_note"][-1]
            attempts.append((configured[-1], notice))

        self.patched["_do_backend_setup"].side_effect = setup
        with mock.patch.object(client, "run_single_round_wrapper", side_effect=attempt):
            self.api._rs()

        self.assertEqual(attempts, [
            ("auto", "CPU selected. Applies at the next round boundary."),
            ("cpu", ""),
        ])


class HardwareLimit(unittest.TestCase):

    def test_explicit_auto_ignores_legacy_cap(self):
        with mock.patch.dict(client.os.environ, {"CROWDGPT_VRAM_GB": "3"}), \
             mock.patch.object(client, "memory_config", {"auto_gb": 8}):
            client.apply_vram_override(None)
            self.assertEqual(client.memory_config["ram_gb"], 3)
            client.apply_vram_override(0)
            self.assertEqual(client.memory_config["ram_gb"], 8)

    def test_invalid_vram_caps_are_rejected(self):
        for value in ("-1", "nan", "inf"):
            with self.assertRaises(ValueError):
                client._vram_limit(value)


class NoUpdate(unittest.TestCase):
    def _check(self, **attrs):
        api = client.Api.__new__(client.Api)
        api.emit = _Events()
        for k, v in attrs.items(): setattr(api, k, v)
        with mock.patch.object(client, "check_for_update", return_value=False) as check, \
             mock.patch.object(client, "_upload_active", return_value=False):
            api._check_updates_between_rounds()
        return check

    def test_checks_between_rounds_by_default(self):
        self._check().assert_called_once_with()

    def test_no_update_skips_the_check(self):
        self._check(no_update=True).assert_not_called()


if __name__ == "__main__":
    unittest.main()
