"""Tests for `--login`: log in, save the session, exit.

Loads its own stubbed copy of client.py through test_coordinator_rejected, so no network, GPU or real checkpoints.

    python -m unittest discover -s tests -v
"""
import argparse
import io
import json
import os
import shutil
import unittest
from unittest import mock

from test_coordinator_rejected import SERVER, _load_client

client, _TMP = _load_client()


def tearDownModule():
    shutil.rmtree(_TMP, ignore_errors=True)


def _args(**kw):
    return argparse.Namespace(**{"user": "alice", "password": "hunter22", "server": SERVER, **kw})


class RunLogin(unittest.TestCase):
    def setUp(self):
        client.CONFIG_FILE.unlink(missing_ok=True)
        self.addCleanup(client.CONFIG_FILE.unlink, missing_ok=True)

    def test_success_saves_a_session_that_headless_and_the_app_can_reuse(self):
        with mock.patch.object(client, "do_login", return_value=("tok-123", None)) as login:
            self.assertEqual(client.run_login(_args()), 0)
        login.assert_called_once_with(SERVER, "alice", "hunter22")
        saved = json.loads(client.CONFIG_FILE.read_text())["session"]
        self.assertEqual(saved, {"token": "tok-123", "username": "alice", "server": SERVER, "remember": True})

    def test_rejected_login_keeps_the_previous_session(self):
        client._save_auth_token(SERVER, "alice", "old-token", True)
        with mock.patch.object(client, "do_login", return_value=(None, "invalid_credentials")):
            self.assertEqual(client.run_login(_args(password="wrong")), 1)
        self.assertEqual(client._load_session()["token"], "old-token")

    def test_without_a_password_or_terminal_it_fails_instead_of_hanging(self):
        env = {k: v for k, v in os.environ.items() if k != "CROWDGPT_PASSWORD"}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("sys.stdin", io.StringIO("")), \
                mock.patch.object(client, "do_login") as login:
            self.assertEqual(client.run_login(_args(password=None)), 2)
        login.assert_not_called()
        self.assertFalse(client.CONFIG_FILE.exists())


class ConfigMigration(unittest.TestCase):
    def test_migrates_session_device_and_preferences_once(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            state = Path(tmp)
            checkpoints = state / "checkpoints"
            checkpoints.mkdir()
            (checkpoints / "auth_token.json").write_text(json.dumps({"token": "fixture-token", "remember": True}))
            (checkpoints / "device_id.json").write_text(json.dumps({"id": "fixture-device"}))
            (checkpoints / "selected_gpu.json").write_text(json.dumps({"index": 2}))
            (checkpoints / "web_token").write_text("fixture-local-web-token")
            with mock.patch.multiple(client, CONFIG_FILE=state / "config.json", CHECKPOINT_DIR=checkpoints, _CONFIG={}):
                self.assertEqual(client._initialize_config(), "fixture-device")
                self.assertEqual(client._load_session()["token"], "fixture-token")
                self.assertEqual(client._load_saved_gpu_idx(), 2)
                self.assertEqual(client._web_access_token(), "fixture-local-web-token")
                self.assertEqual(client._initialize_config(), "fixture-device")
                self.assertFalse(list(checkpoints.iterdir()))
                if client.os.name != "nt":
                    self.assertEqual(client.CONFIG_FILE.stat().st_mode & 0o777, 0o600)

    def test_option_precedence_and_environment_opt_out(self):
        environment = {"CROWDGPT_ROUNDS": "3", "CROWDGPT_GPU_INDEX": "1"}
        config = {"settings": {"rounds": 4}, "preferences": {"rounds": 2, "gpu_index": 7}}
        with mock.patch.dict(client.os.environ, environment, clear=True), \
             mock.patch.multiple(client, _CONFIG=config, _CLI_OPTIONS={"CROWDGPT_ROUNDS": "5"}):
            self.assertEqual(client._setting("CROWDGPT_ROUNDS"), "5")
            self.assertEqual(client._settings_env()["CROWDGPT_ROUNDS"], "5")
            client._CLI_OPTIONS.clear()
            self.assertEqual(client._setting("CROWDGPT_ROUNDS"), "4")
            self.assertEqual(client._setting("CROWDGPT_GPU_INDEX"), "1")
            config["inherit_environment"] = False
            self.assertEqual(client._setting("CROWDGPT_GPU_INDEX"), "7")


if __name__ == "__main__":
    unittest.main()
