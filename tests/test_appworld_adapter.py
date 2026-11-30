from unittest import TestCase
from unittest.mock import MagicMock, patch

from forge import appworld_adapter


class AppWorldAdapterTests(TestCase):
    def test_open_appworld_task_defaults_to_local_python_without_docker(self):
        fake_world = MagicMock()
        with (
            patch.object(appworld_adapter, "AppWorld") as mock_appworld,
            patch.object(appworld_adapter.signal, "SIGALRM", create=True),
        ):
            mock_appworld.return_value.__enter__.return_value = fake_world
            with appworld_adapter.open_appworld_task("82e2fac_1", experiment_name="exp") as env:
                self.assertIs(env.world, fake_world)

        kwargs = mock_appworld.call_args.kwargs
        self.assertIsNone(kwargs["remote_environment_url"])
        self.assertFalse(kwargs["remote_docker"])
        self.assertNotIn("timeout_seconds", kwargs)

    def test_open_appworld_task_disables_sigalrm_timeout_on_windows_local_mode(self):
        fake_world = MagicMock()
        with (
            patch.object(appworld_adapter, "AppWorld") as mock_appworld,
            patch.object(appworld_adapter, "hasattr", return_value=False, create=True),
        ):
            mock_appworld.return_value.__enter__.return_value = fake_world
            with appworld_adapter.open_appworld_task("82e2fac_1", experiment_name="exp"):
                pass

        kwargs = mock_appworld.call_args.kwargs
        self.assertIsNone(kwargs["remote_environment_url"])
        self.assertFalse(kwargs["remote_docker"])
        self.assertIsNone(kwargs["timeout_seconds"])

    def test_open_appworld_task_remote_mode_defaults_to_non_docker_unless_enabled(self):
        with patch.object(appworld_adapter, "AppWorld") as mock_appworld:
            with appworld_adapter.open_appworld_task(
                "82e2fac_1", experiment_name="exp", environment_url="http://127.0.0.1:8000",
            ):
                pass
            self.assertEqual(mock_appworld.call_args.kwargs["remote_environment_url"], "http://127.0.0.1:8000")
            self.assertFalse(mock_appworld.call_args.kwargs["remote_docker"])

            with appworld_adapter.open_appworld_task(
                "82e2fac_1",
                experiment_name="exp",
                environment_url="http://127.0.0.1:8000",
                remote_docker=True,
            ):
                pass
            self.assertTrue(mock_appworld.call_args.kwargs["remote_docker"])

    def test_utf8_open_defaults_to_utf8_for_text_modes_only(self):
        with patch("builtins.open") as mock_open:
            appworld_adapter._utf8_open("report.md", "w")
            self.assertEqual(mock_open.call_args.kwargs["encoding"], "utf-8")

            appworld_adapter._utf8_open("data.bin", "rb")
            self.assertNotIn("encoding", mock_open.call_args.kwargs)
