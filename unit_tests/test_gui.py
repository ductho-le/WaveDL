"""Exercise the standalone GUI's workspace and subprocess boundary without ML imports.

Can also run with stdlib only: python -m unittest discover -s unit_tests -p test_gui.py
"""

import importlib.util
import json
import os
import re
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen


APP_PATH = Path(__file__).resolve().parents[1] / "src/wavedl/gui/app.py"
spec = importlib.util.spec_from_file_location("standalone_gui", APP_PATH)
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


class TestGUIWorkspace(unittest.TestCase):
    def setUp(self):
        self.workspace = tempfile.TemporaryDirectory(prefix="wavedl-gui-")
        self.addCleanup(self.workspace.cleanup)
        self.root = Path(self.workspace.name).resolve()
        self.trainer = app.TrainingManager()
        for name, value in (
            ("WORKSPACE_ROOT", self.root),
            ("DEFAULT_CONFIG_PATH", self.root / "config.yaml"),
            ("TRAINER", self.trainer),
        ):
            patcher = patch.object(app, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), app.WaveDLGUIHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.close_server)

    def close_server(self):
        self.trainer.stop()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def request(self, path, payload=None, extra_headers=None, *, include_token=True):
        data = json.dumps(payload).encode() if payload is not None else None
        headers = {"Content-Type": "application/json"}
        if include_token and path.startswith("/api/"):
            headers["X-WaveDL-Token"] = app.SESSION_TOKEN
        if extra_headers:
            headers.update(extra_headers)
        request = Request(
            f"http://127.0.0.1:{self.server.server_port}{path}",
            data=data,
            headers=headers,
        )
        with urlopen(request, timeout=5) as response:
            return response.read()

    def test_static_assets(self):
        html = self.request("/").decode()
        self.assertIn('<link rel="stylesheet" href="/style.css">', html)
        self.assertIn('<script src="/app.js"></script>', html)
        self.assertNotRegex(html, r"(?i)<style\b")
        self.assertEqual(len(re.findall(r"(?i)<script\b", html)), 2)
        inline_scripts = re.findall(r"<script>(.*?)</script>", html, re.DOTALL)
        self.assertEqual(len(inline_scripts), 1)
        self.assertIn('localStorage.getItem("wavedl-theme")', inline_scripts[0])

        for path, content_type in (
            ("/style.css", "text/css; charset=utf-8"),
            ("/app.js", "text/javascript; charset=utf-8"),
        ):
            with (
                self.subTest(path=path),
                urlopen(
                    f"http://127.0.0.1:{self.server.server_port}{path}", timeout=5
                ) as response,
            ):
                content = response.read()
                self.assertEqual(response.status, 200)
                self.assertEqual(response.headers["Content-Type"], content_type)
                self.assertEqual(response.headers["Cache-Control"], "no-store")
                self.assertEqual(int(response.headers["Content-Length"]), len(content))
                self.assertTrue(content.strip())
        with self.assertRaises(HTTPError) as raised:
            self.request("/secret.py")
        self.assertEqual(raised.exception.code, 404)

    def test_html_browse_and_default_config_use_workspace(self):
        (self.root / "dataset.npz").touch()
        html = self.request("/").decode()
        self.assertIn('value="config.yaml"', html)
        info = json.loads(self.request("/api/info"))
        self.assertEqual(info["workspace_root"], str(self.root))
        self.assertEqual(info["default_config"], "config.yaml")
        self.assertFalse(info["has_default_config"])
        listing = json.loads(self.request("/api/browse"))
        self.assertEqual(listing["current_dir"], str(self.root))
        self.assertEqual(listing["entries"][0]["path"], "dataset.npz")
        result = json.loads(
            self.request(
                "/api/config",
                {"config": {"model": "cnn", "epochs": 2, "precision": "no"}},
            )
        )
        self.assertEqual(result["resolved_path"], str(self.root / "config.yaml"))
        self.assertIn("model: cnn", (self.root / "config.yaml").read_text())
        loaded = json.loads(self.request("/api/config"))
        self.assertEqual(
            loaded["config"], {"model": "cnn", "epochs": 2, "precision": "no"}
        )

    def test_training_inherits_workspace_and_environment(self):
        # A real child process records its launch context in place of costly training.
        child = (
            "import json, os, pathlib, sys; "
            "pathlib.Path('launch.json').write_text(json.dumps({"
            "'cwd': os.getcwd(), 'args': sys.argv[1:], "
            "'pythonpath': os.environ.get('PYTHONPATH')})); "
            "print('training completed')"
        )
        with (
            patch.object(
                app,
                "_resolve_wavedl_command",
                return_value=[sys.executable, "-c", child],
            ),
            patch.dict(os.environ, {"PYTHONPATH": "user-supplied-path"}),
        ):
            self.request(
                "/api/train/start",
                {"config": {"model": "cnn"}, "num_gpus": 2},
            )
        process = self.trainer.process
        try:
            self.assertEqual(process.wait(timeout=10), 0)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
        context = json.loads((self.root / "launch.json").read_text())
        self.assertEqual(Path(context["cwd"]), self.root)
        self.assertEqual(context["pythonpath"], "user-supplied-path")
        self.assertEqual(
            context["args"],
            ["--num_gpus", "2", "--config", str(self.root / "config.yaml")],
        )
        self.assertTrue((self.root / "config.yaml").is_file())

    def test_export_launches_wavedl_test_and_rejects_missing_checkpoint(self):
        (self.root / "run" / "best_checkpoint").mkdir(parents=True)
        (self.root / "test.npz").touch()
        child = (
            "import json, pathlib, sys; "
            "pathlib.Path('args.json').write_text(json.dumps(sys.argv[1:]))"
        )
        payload = {"mode": "export", "checkpoint": "missing", "data_path": "test.npz"}
        with self.assertRaises(HTTPError) as err:
            self.request("/api/test/start", payload)
        self.assertEqual(err.exception.code, 400)
        self.assertIn("Checkpoint folder not found", err.exception.read().decode())
        payload["checkpoint"] = "run/best_checkpoint"
        with patch.object(
            app, "_resolve_wavedl_command", return_value=[sys.executable, "-c", child]
        ) as resolve:
            self.request("/api/test/start", payload)
        resolve.assert_called_once_with("wavedl-test", "wavedl.test")
        self.assertEqual(self.trainer.process.wait(timeout=10), 0)
        self.assertEqual(
            json.loads((self.root / "args.json").read_text()),
            [
                "--checkpoint",
                str(self.root / "run" / "best_checkpoint"),
                "--data_path",
                str(self.root / "test.npz"),
                "--output_dir",
                str(self.root / "test_results"),
                "--export",
                "onnx",
            ],
        )

    def test_failed_launch_preserves_state_and_allows_retry(self):
        finished = threading.Event()
        stream_output = self.trainer._stream_output

        def capture_output(process):
            try:
                stream_output(process)
            finally:
                finished.set()

        with patch.object(self.trainer, "_stream_output", side_effect=capture_output):
            # Cover both a failed first launch and failure after a completed job.
            for previous_job in (False, True):
                with self.subTest(previous_job=previous_job):
                    before = self.trainer.status()
                    with (
                        patch.object(
                            app,
                            "_resolve_wavedl_command",
                            return_value=[str(self.root / "missing-executable")],
                        ),
                        self.assertRaises(HTTPError) as error,
                    ):
                        self.request("/api/train/start", {"config": {"model": "cnn"}})
                    self.assertEqual(error.exception.code, 400)
                    error.exception.close()
                    status = json.loads(self.request("/api/train/status"))
                    self.assertFalse(status["running"])
                    for key in ("pid", "exit_code", "cmd", "logs", "next_offset"):
                        self.assertEqual(status[key], before[key])
                    self.assertFalse(
                        json.loads(self.request("/api/train/stop", {}))["running"]
                    )

                    finished.clear()
                    with patch.object(
                        app,
                        "_resolve_wavedl_command",
                        return_value=[sys.executable, "-c", "print('retry completed')"],
                    ):
                        self.request("/api/train/start", {"config": {"model": "cnn"}})
                    process = self.trainer.process
                    try:
                        self.assertTrue(finished.wait(timeout=10))
                    finally:
                        if process.poll() is None:
                            process.kill()
                            process.wait(timeout=5)
                            finished.wait(timeout=5)
                    status = json.loads(self.request("/api/train/status"))
                    self.assertFalse(status["running"])
                    self.assertEqual(status["exit_code"], 0)
                    self.assertIn("retry completed", status["logs"])
                    self.assertEqual(status["logs"][-1], "[Process exited with code 0]")

    def test_stop_when_idle_returns_without_deadlocking(self):
        status = json.loads(self.request("/api/train/stop", {}))
        self.assertFalse(status["running"])

    def test_active_environment_command_precedes_path(self):
        scripts = self.root / "scripts"
        scripts.mkdir()
        executable = scripts / (
            "wavedl-train.exe" if os.name == "nt" else "wavedl-train"
        )
        executable.touch(mode=0o755)
        with (
            patch.object(app.sysconfig, "get_path", return_value=str(scripts)),
            patch.object(
                app.shutil, "which", return_value="other/wavedl-train"
            ) as which,
        ):
            self.assertEqual(app._resolve_wavedl_command(), [str(executable)])
            which.assert_not_called()
        executable.unlink()
        with (
            patch.object(app.sysconfig, "get_path", return_value=str(scripts)),
            patch.object(app.shutil, "which", return_value=None),
        ):
            self.assertEqual(
                app._resolve_wavedl_command(), [sys.executable, "-m", "wavedl.launcher"]
            )

    def test_browser_csrf_and_origin_enforcement(self):
        origin = f"http://127.0.0.1:{self.server.server_port}"
        # Browser-originated POST without X-WaveDL-Token must be rejected with 403
        with self.assertRaises(HTTPError) as err:
            self.request(
                "/api/config",
                {"config": {"model": "cnn"}},
                extra_headers={"Origin": origin},
                include_token=False,
            )
        self.assertEqual(err.exception.code, 403)
        err.exception.close()

        # Non-browser POST without Origin/Sec-Fetch-Site and without token must ALSO be 403
        with self.assertRaises(HTTPError) as no_origin_err:
            self.request(
                "/api/config",
                {"config": {"model": "cnn"}},
                include_token=False,
            )
        self.assertEqual(no_origin_err.exception.code, 403)
        no_origin_err.exception.close()

        # Protected API GET without token must be rejected with 403
        for api_path in (
            "/api/browse",
            "/api/config",
            "/api/check_path?path=config.yaml",
        ):
            with self.assertRaises(HTTPError) as get_err:
                self.request(api_path, include_token=False)
            self.assertEqual(get_err.exception.code, 403)
            get_err.exception.close()

        # Cross-port Origin on loopback must be rejected even with token
        wrong_port = self.server.server_port + 1
        with self.assertRaises(HTTPError) as port_err:
            self.request(
                "/api/config",
                {"config": {"model": "cnn"}},
                extra_headers={
                    "Origin": f"http://127.0.0.1:{wrong_port}",
                    "X-WaveDL-Token": app.SESSION_TOKEN,
                },
            )
        self.assertEqual(port_err.exception.code, 403)
        port_err.exception.close()

        # Browser-originated POST with valid X-WaveDL-Token succeeds
        res = json.loads(
            self.request(
                "/api/config",
                {"config": {"model": "cnn"}},
                extra_headers={
                    "Origin": origin,
                    "X-WaveDL-Token": app.SESSION_TOKEN,
                },
            )
        )
        self.assertTrue(res["ok"])

        # Cross-origin POST must be rejected even with token
        with self.assertRaises(HTTPError) as cross_err:
            self.request(
                "/api/config",
                {"config": {"model": "cnn"}},
                extra_headers={
                    "Origin": "http://evil.example:9999",
                    "X-WaveDL-Token": app.SESSION_TOKEN,
                },
            )
        self.assertEqual(cross_err.exception.code, 403)
        cross_err.exception.close()

        # HTML response includes security headers
        req = Request(f"http://127.0.0.1:{self.server.server_port}/")
        with urlopen(req, timeout=5) as resp:
            self.assertEqual(resp.headers.get("X-Frame-Options"), "DENY")
            self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
            csp = resp.headers.get("Content-Security-Policy", "")
            policy = {
                parts[0]: parts[1:]
                for directive in csp.split(";")
                if (parts := directive.split())
            }
            self.assertEqual(policy["frame-ancestors"], ["'none'"])
            for directive in ("script-src", "style-src"):
                self.assertIn("'self'", policy[directive])
                self.assertIn("'unsafe-inline'", policy[directive])

    def test_workspace_confinement_and_input_validation(self):
        # NUL bytes return 400 JSON rather than unhandled 500
        for bad_path in ("/api/check_path?path=foo%00bar", "/api/browse?dir=foo%00bar"):
            with self.assertRaises(HTTPError) as nul_err:
                self.request(bad_path)
            self.assertEqual(nul_err.exception.code, 400)
            nul_err.exception.close()

        # Restrict-workspace blocks escaping paths
        with patch.object(app, "RESTRICT_WORKSPACE", True):
            with self.assertRaises(HTTPError) as esc_err:
                self.request("/api/config?path=../escape.yaml")
            self.assertEqual(esc_err.exception.code, 400)
            esc_err.exception.close()
            with self.assertRaises(HTTPError) as browse_err:
                self.request("/api/browse?dir=..")
            self.assertEqual(browse_err.exception.code, 400)
            browse_err.exception.close()

        # Boolean integers and option-like import_modules are rejected
        with self.assertRaises(HTTPError) as bool_gpu_err:
            self.request(
                "/api/train/start",
                {"config": {"model": "cnn"}, "num_gpus": True},
            )
        self.assertEqual(bool_gpu_err.exception.code, 400)
        bool_gpu_err.exception.close()

        (self.root / "ckpt").mkdir()
        (self.root / "test.npz").touch()
        with self.assertRaises(HTTPError) as bool_ic_err:
            self.request(
                "/api/test/start",
                {
                    "mode": "test",
                    "checkpoint": "ckpt",
                    "data_path": "test.npz",
                    "input_channels": True,
                },
            )
        self.assertEqual(bool_ic_err.exception.code, 400)
        bool_ic_err.exception.close()

        with self.assertRaises(HTTPError) as dash_mod_err:
            self.request(
                "/api/test/start",
                {
                    "mode": "test",
                    "checkpoint": "ckpt",
                    "data_path": "test.npz",
                    "import_modules": ["--malicious"],
                },
            )
        self.assertEqual(dash_mod_err.exception.code, 400)
        dash_mod_err.exception.close()

    def test_test_start_forwards_optional_flags(self):
        (self.root / "run" / "best_checkpoint").mkdir(parents=True)
        (self.root / "test.npz").touch()
        child = (
            "import json, pathlib, sys; "
            "pathlib.Path('test_args.json').write_text(json.dumps(sys.argv[1:]))"
        )
        payload = {
            "mode": "export",
            "checkpoint": "run/best_checkpoint",
            "data_path": "test.npz",
            "output_dir": "out",
            "input_channels": 5,
            "batch_size": 16,
            "export_opset": 18,
            "plot_format": "pdf",
            "input_key": "X",
            "output_key": "Y",
            "no_tf32": True,
            "no_denorm": True,
            "allow_pickle": True,
            "import_modules": ["my_mod"],
        }
        with patch.object(
            app, "_resolve_wavedl_command", return_value=[sys.executable, "-c", child]
        ):
            self.request("/api/test/start", payload)
        self.assertEqual(self.trainer.process.wait(timeout=10), 0)
        argv = json.loads((self.root / "test_args.json").read_text())
        for expected in (
            "--input_channels",
            "5",
            "--batch_size",
            "16",
            "--export_opset",
            "18",
            "--plot_format",
            "pdf",
            "--input_key",
            "X",
            "--output_key",
            "Y",
            "--no_tf32",
            "--no_denorm",
            "--allow_pickle",
            "--import",
            "my_mod",
            "--export",
            "onnx",
        ):
            self.assertIn(expected, argv)

    def test_carriage_return_progress_collapses_into_single_line(self):
        finished = threading.Event()
        stream_output = self.trainer._stream_output

        def capture_output(process):
            try:
                stream_output(process)
            finally:
                finished.set()

        child = (
            "import sys; "
            "sys.stdout.write('step 1\\rstep 2\\rstep 3\\rstep 100%\\n'); "
            "sys.stdout.write('done\\n'); "
            "sys.stdout.flush()"
        )
        with (
            patch.object(self.trainer, "_stream_output", side_effect=capture_output),
            patch.object(
                app,
                "_resolve_wavedl_command",
                return_value=[sys.executable, "-c", child],
            ),
        ):
            self.request("/api/train/start", {"config": {"model": "cnn"}})
            self.assertTrue(finished.wait(timeout=10))
        status = json.loads(self.request("/api/train/status"))
        self.assertIn("step 100%", status["logs"])
        self.assertIn("done", status["logs"])
        self.assertNotIn("step 1", status["logs"])
        self.assertNotIn("step 2", status["logs"])

    def test_yaml_canonicalization_and_precision_no(self):
        raw = (
            "model: cnn\n"
            "precision: no\n"
            "loss: l1\n"
            "optimizer:\n"
            "  lr: 0.0005\n"
            "training:\n"
            "  batch_size: 32\n"
        )
        parsed = app.parse_yaml_text(raw)
        self.assertEqual(parsed["precision"], "no")
        canonical = app._flatten_config(parsed)
        self.assertEqual(canonical["precision"], "no")
        self.assertEqual(canonical["loss"], "mae")
        self.assertAlmostEqual(canonical["lr"], 0.0005)
        self.assertEqual(canonical["batch_size"], 32)
        self.assertNotIn("optimizer_lr", canonical)
        self.assertNotIn("training_batch_size", canonical)

        # Also check /api/config/parse round-trip
        res = json.loads(self.request("/api/config/parse", {"raw_yaml": raw}))
        self.assertEqual(res["config"]["precision"], "no")
        self.assertEqual(res["config"]["loss"], "mae")
        self.assertAlmostEqual(res["config"]["lr"], 0.0005)

    def test_config_rejects_non_yaml_extension(self):
        with self.assertRaises(HTTPError) as err:
            self.request("/api/config?path=notes.txt")
        self.assertEqual(err.exception.code, 400)
        err.exception.close()

    def test_stdlib_yaml_scientific_nested_and_dump_scalars(self):
        sample_yaml = (
            "model: cnn\n"
            "lr: 1e-4\n"
            "precision: no\n"
            'run_name: "foo \\" # not a comment"\n'
            'constraint: [true, "max(y0, y1) < 10"]\n'
            "nested:\n"
            "  alpha: 2.5e-3\n"
            "  enabled: true\n"
            "items:\n"
            "  - true\n"
            "  - 10\n"
        )
        with patch.object(app, "_pyyaml", None):
            parsed = app.parse_yaml_text(sample_yaml)
            self.assertAlmostEqual(parsed["lr"], 1e-4)
            self.assertEqual(parsed["precision"], "no")
            self.assertEqual(parsed["run_name"], 'foo " # not a comment')
            self.assertEqual(parsed["constraint"], [True, "max(y0, y1) < 10"])
            self.assertAlmostEqual(parsed["nested_alpha"], 2.5e-3)
            self.assertIs(parsed["nested_enabled"], True)
            self.assertEqual(parsed["items"], [True, 10])

        if app._pyyaml is not None:
            self.assertEqual(app.parse_yaml_text(sample_yaml), parsed)

        dumped = app._dump_yaml_kv("flags", [True, None, "yes"])
        self.assertEqual(dumped, 'flags: [true, null, "yes"]')

    def test_model_catalog_and_preprocessing_parity(self):
        html = self.request("/").decode()
        script = self.request("/app.js").decode()
        for expected in ('"inversionnet"', '"inversionnet_resize"'):
            self.assertIn(expected, script)
        for expected in (
            "val_data_path",
            "input_transform",
            "target_scaling",
            "no_tf32",
            "cache_dir",
        ):
            self.assertIn(expected, html)

        # Verify exact parity with live model registry when ML stack is installed
        if importlib.util.find_spec("torch") is None:
            return
        from wavedl.models import list_models

        catalog_names = set(re.findall(r'\{\s*name:\s*"([^"]+)"\s*,\s*cat:', script))
        self.assertEqual(catalog_names, set(list_models()))

    def test_yaml_bare_dot_and_none_scalar_handling(self):
        raw = "output_dir: .\ninput_transform: none\n"
        with patch.object(app, "_pyyaml", None):
            parsed_stdlib = app.parse_yaml_text(raw)
        self.assertEqual(parsed_stdlib["output_dir"], ".")
        self.assertEqual(parsed_stdlib["input_transform"], "none")
        if app._pyyaml is not None:
            parsed_pyyaml = app.parse_yaml_text(raw)
            self.assertEqual(parsed_pyyaml["output_dir"], ".")
            self.assertEqual(parsed_pyyaml["input_transform"], "none")

    def test_malformed_host_and_origin_headers_return_4xx_json(self):
        import http.client

        # Malformed Host port must return 400 JSON rather than 500
        conn = http.client.HTTPConnection(
            "127.0.0.1", self.server.server_port, timeout=5
        )
        try:
            conn.request(
                "GET",
                "/api/info",
                headers={
                    "Host": "127.0.0.1:notaport",
                    "X-WaveDL-Token": app.SESSION_TOKEN,
                },
            )
            resp = conn.getresponse()
            body = json.loads(resp.read().decode())
            self.assertEqual(resp.status, 400)
            self.assertIn("Host", body["error"])
        finally:
            conn.close()

        # Malformed Origin port on POST must return 403 JSON rather than 500
        conn = http.client.HTTPConnection(
            "127.0.0.1", self.server.server_port, timeout=5
        )
        try:
            conn.request(
                "POST",
                "/api/config",
                body=json.dumps({"config": {"model": "cnn"}}),
                headers={
                    "Content-Type": "application/json",
                    "Origin": "http://127.0.0.1:notaport",
                    "X-WaveDL-Token": app.SESSION_TOKEN,
                },
            )
            resp = conn.getresponse()
            body = json.loads(resp.read().decode())
            self.assertEqual(resp.status, 403)
            self.assertIn("error", body)
        finally:
            conn.close()

    def test_train_start_rejects_empty_raw_yaml(self):
        (self.root / "config.yaml").write_text("model: cnn\n", encoding="utf-8")
        with self.assertRaises(HTTPError) as err:
            self.request(
                "/api/train/start",
                {"path": "config.yaml", "raw_yaml": "   \n  "},
            )
        self.assertEqual(err.exception.code, 400)
        body = json.loads(err.exception.read().decode())
        self.assertIn("raw_yaml", body["error"])
        err.exception.close()

    def test_model_rendering_avoids_inline_dom_xss(self):
        for path in ("/", "/app.js"):
            with self.subTest(path=path):
                content = self.request(path).decode()
                self.assertNotIn('onclick="chooseModel(', content)
                self.assertNotIn('onclick="setModelCat(', content)
                self.assertNotIn(
                    'document.getElementById("modelCatPills").innerHTML', content
                )
                self.assertNotIn("grid.innerHTML =", content)

    def test_model_kwargs_yaml_roundtrip(self):
        raw_block = (
            "model: inversionnet_resize\n"
            "model_kwargs:\n"
            "  base_channels: 16\n"
            "  bottleneck_grid: 2\n"
            "  upsample_mode: nearest\n"
        )
        raw_nested = (
            "model: inversionnet\n"
            "training:\n"
            "  model_kwargs:\n"
            "    base_channels: 8\n"
            "    norm: none\n"
        )
        raw_flow = 'model: cnn\nmodel_kwargs: {"base_channels": 12}\n'

        expected_block = {
            "base_channels": 16,
            "bottleneck_grid": 2,
            "upsample_mode": "nearest",
        }
        for label, use_pyyaml in (("pyyaml", True), ("stdlib", False)):
            with self.subTest(parser=label):
                ctx = (
                    patch.object(app, "_pyyaml", None)
                    if not use_pyyaml
                    else patch.object(app, "_pyyaml", app._pyyaml)
                )
                with ctx:
                    parsed = app._flatten_config(app.parse_yaml_text(raw_block))
                    self.assertEqual(parsed["model"], "inversionnet_resize")
                    self.assertEqual(parsed["model_kwargs"], expected_block)
                    self.assertNotIn("model_kwargs_base_channels", parsed)

                    nested = app._flatten_config(app.parse_yaml_text(raw_nested))
                    self.assertEqual(
                        nested["model_kwargs"], {"base_channels": 8, "norm": "none"}
                    )

                    flow = app._flatten_config(app.parse_yaml_text(raw_flow))
                    self.assertEqual(flow["model_kwargs"], {"base_channels": 12})

        # API parse, save (structured config), and reload round-trip
        parsed_api = json.loads(
            self.request("/api/config/parse", {"raw_yaml": raw_block})
        )
        self.assertEqual(parsed_api["config"]["model_kwargs"], expected_block)

        saved = json.loads(
            self.request(
                "/api/config",
                {
                    "config": {
                        "model": "inversionnet_resize",
                        "model_kwargs": expected_block,
                    }
                },
            )
        )
        self.assertIn("model_kwargs:\n  base_channels: 16", saved["yaml"])
        reloaded = json.loads(self.request("/api/config"))
        self.assertEqual(reloaded["config"]["model_kwargs"], expected_block)

        # Client JS must preserve nested mappings instead of stringifying them
        script = self.request("/app.js").decode()
        self.assertIn('"model_kwargs"', script)
        self.assertIn("fmtEntry(", script)

    def test_non_loopback_bind_requires_allow_remote_flag(self):
        with (
            patch.object(
                sys, "argv", ["wavedl-gui", "--host", "0.0.0.0", "--no-browser"]
            ),
            self.assertRaises(SystemExit) as raised,
        ):
            app.main()
        self.assertEqual(raised.exception.code, 2)

    def test_wildcard_allow_remote_requires_allowed_hosts(self):
        with (
            patch.object(
                sys,
                "argv",
                ["wavedl-gui", "--host", "0.0.0.0", "--allow-remote", "--no-browser"],
            ),
            self.assertRaises(SystemExit) as raised,
        ):
            app.main()
        self.assertEqual(raised.exception.code, 2)

    def test_invalid_port_rejected_and_find_free_port_capped(self):
        for bad_port in ("0", "-1", "65536", "70000"):
            with (
                self.subTest(port=bad_port),
                patch.object(
                    sys,
                    "argv",
                    ["wavedl-gui", "--port", bad_port, "--no-browser"],
                ),
                self.assertRaises(SystemExit) as raised,
            ):
                app.main()
            self.assertEqual(raised.exception.code, 2)

        # Ensure _find_free_port never attempts ports > 65535
        port = app._find_free_port("127.0.0.1", 65530)
        self.assertTrue(1 <= port <= 65535)

    def test_remote_mode_omits_html_token_and_enforces_allowed_hosts(self):
        import http.client

        class _RemoteServer(ThreadingHTTPServer):
            allow_remote = True
            extra_allowed_hosts = frozenset(
                {"127.0.0.1", "localhost", "::1", "gpu-node-03"}
            )

        remote_server = _RemoteServer(("127.0.0.1", 0), app.WaveDLGUIHandler)
        remote_thread = threading.Thread(
            target=remote_server.serve_forever, daemon=True
        )
        remote_thread.start()
        try:
            port = remote_server.server_port
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                # Unknown Host (DNS rebinding) must be rejected with 403 even on wildcard/remote
                conn.request("GET", "/", headers={"Host": f"evil.example:{port}"})
                rebinding_resp = conn.getresponse()
                rebinding_resp.read()
                self.assertEqual(rebinding_resp.status, 403)

                # Configured hostname (M22) is accepted, and HTML must NOT embed SESSION_TOKEN
                conn.request("GET", "/", headers={"Host": f"gpu-node-03:{port}"})
                ok_resp = conn.getresponse()
                html = ok_resp.read().decode("utf-8")
                self.assertEqual(ok_resp.status, 200)
                self.assertIn('<meta name="wavedl-token" content="" />', html)
                self.assertNotIn(app.SESSION_TOKEN, html)

                # API call with matching Host + valid token succeeds; cross-origin fails
                conn.request(
                    "POST",
                    "/api/config/parse",
                    body=json.dumps({"raw_yaml": "model: cnn\n"}),
                    headers={
                        "Host": f"gpu-node-03:{port}",
                        "Origin": f"http://gpu-node-03:{port}",
                        "Content-Type": "application/json",
                        "X-WaveDL-Token": app.SESSION_TOKEN,
                    },
                )
                post_ok = conn.getresponse()
                post_ok.read()
                self.assertEqual(post_ok.status, 200)

                conn.request(
                    "POST",
                    "/api/config/parse",
                    body=json.dumps({"raw_yaml": "model: cnn\n"}),
                    headers={
                        "Host": f"gpu-node-03:{port}",
                        "Origin": f"http://evil.example:{port}",
                        "Content-Type": "application/json",
                        "X-WaveDL-Token": app.SESSION_TOKEN,
                    },
                )
                post_bad = conn.getresponse()
                post_bad.read()
                self.assertEqual(post_bad.status, 403)
            finally:
                conn.close()
        finally:
            remote_server.shutdown()
            remote_server.server_close()
            remote_thread.join(timeout=5)

    def test_restrict_workspace_blocks_yaml_and_import_module_escapes(self):
        outside = tempfile.TemporaryDirectory(prefix="wavedl-outside-")
        self.addCleanup(outside.cleanup)
        outside_dir = Path(outside.name).resolve()
        outside_py = outside_dir / "evil.py"
        outside_py.write_text("x = 1\n", encoding="utf-8")
        (self.root / "ckpt").mkdir()
        (self.root / "test.npz").touch()
        in_ws_py = self.root / "custom_mod.py"
        in_ws_py.write_text("x = 1\n", encoding="utf-8")

        with patch.object(app, "RESTRICT_WORKSPACE", True):
            # Out-of-workspace import_modules in /api/test/start must be blocked
            with self.assertRaises(HTTPError) as err:
                self.request(
                    "/api/test/start",
                    {
                        "mode": "test",
                        "checkpoint": "ckpt",
                        "data_path": "test.npz",
                        "import_modules": [str(outside_py)],
                    },
                )
            self.assertEqual(err.exception.code, 400)
            self.assertIn("escapes workspace", err.exception.read().decode())
            err.exception.close()

            # Out-of-workspace YAML path keys in /api/train/start must be blocked
            for key, bad_val in (
                ("data_path", str(outside_dir / "secret.npz")),
                ("val_data_path", str(outside_dir / "val.npz")),
                ("output_dir", str(outside_dir / "out")),
                ("cache_dir", str(outside_dir / "cache")),
                ("resume", str(outside_dir / "ckpt")),
                ("constraint_file", str(outside_py)),
                ("import_modules", [str(outside_py)]),
            ):
                with self.subTest(yaml_key=key):
                    with self.assertRaises(HTTPError) as train_err:
                        self.request(
                            "/api/train/start",
                            {"config": {"model": "cnn", key: bad_val}},
                        )
                    self.assertEqual(train_err.exception.code, 400)
                    self.assertIn(
                        "escapes workspace", train_err.exception.read().decode()
                    )
                    train_err.exception.close()

            # Existing on-disk config.yaml with escaping paths must also be rejected when launched by path
            (self.root / "bad.yaml").write_text(
                f"model: cnn\noutput_dir: {outside_dir}\n", encoding="utf-8"
            )
            with self.assertRaises(HTTPError) as disk_err:
                self.request("/api/train/start", {"path": "bad.yaml"})
            self.assertEqual(disk_err.exception.code, 400)
            self.assertIn("escapes workspace", disk_err.exception.read().decode())
            disk_err.exception.close()

            # In-workspace .py import_modules and dotted module names are allowed
            child = "import sys; print('ok')"
            with patch.object(
                app,
                "_resolve_wavedl_command",
                return_value=[sys.executable, "-c", child],
            ):
                self.request(
                    "/api/test/start",
                    {
                        "mode": "test",
                        "checkpoint": "ckpt",
                        "data_path": "test.npz",
                        "import_modules": [str(in_ws_py), "wavedl.models"],
                    },
                )
            self.assertEqual(self.trainer.process.wait(timeout=10), 0)

    def test_stop_kills_orphan_descendant_holding_stdout_pipe(self):
        if os.name != "posix":
            self.skipTest("POSIX process-group test")
        import time

        script = (
            "import subprocess, sys, time; "
            "p = subprocess.Popen([sys.executable, '-c', "
            "'import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); "
            'print("CHILD_" + "READY", flush=True); time.sleep(30)\']); '
            "time.sleep(30)"
        )
        self.trainer.run([sys.executable, "-c", script])
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if any(line == "CHILD_READY" for line in self.trainer.logs):
                break
            time.sleep(0.05)
        self.assertTrue(any(line == "CHILD_READY" for line in self.trainer.logs))
        pgid = self.trainer._pgid
        self.assertIsNotNone(pgid)

        status = self.trainer.stop(sigint_timeout=0.5, sigterm_timeout=0.5)
        self.assertFalse(status["running"])
        self.assertFalse(self.trainer.is_running())
        self.assertIsNotNone(status["exit_code"])
        with self.assertRaises(ProcessLookupError):
            os.killpg(pgid, 0)

        # A subsequent job must start cleanly without being wedged
        self.trainer.run([sys.executable, "-c", "print('recovered')"])
        self.assertEqual(self.trainer.process.wait(timeout=10), 0)

    def test_stream_output_reaps_orphan_after_leader_natural_exit(self):
        if os.name != "posix":
            self.skipTest("POSIX process-group test")
        import time

        self.trainer._orphan_grace_timeout = 0.4
        script = (
            "import subprocess, sys; "
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
            "print('LEADER_DONE', flush=True)"
        )
        self.trainer.run([sys.executable, "-c", script])
        pgid = self.trainer._pgid
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and self.trainer.is_running():
            time.sleep(0.05)
        self.assertFalse(self.trainer.is_running())
        self.assertEqual(self.trainer.exit_code, 0)
        with self.assertRaises(ProcessLookupError):
            os.killpg(pgid, 0)

    def test_nested_yaml_serialization_and_stdlib_bool_parity(self):
        cfg = {
            "model": "unet_fwi",
            "model_kwargs": {
                "strides": [[2, 1], [2, 1]],
                "blocks": [{"k": 3, "on": True}],
                "no": "literal",
                "a: b": 7,
            },
        }
        dumped = app.format_config_yaml(cfg)
        self.assertIn("strides: [[2, 1], [2, 1]]", dumped)
        self.assertIn('"no": literal', dumped)
        self.assertIn('"a: b": 7', dumped)

        for label, use_pyyaml in (("pyyaml", True), ("stdlib", False)):
            if use_pyyaml and app._pyyaml is None:
                continue
            with self.subTest(parser=label):
                ctx = (
                    patch.object(app, "_pyyaml", None)
                    if not use_pyyaml
                    else patch.object(app, "_pyyaml", app._pyyaml)
                )
                with ctx:
                    parsed = app.parse_yaml_text(dumped)
                    self.assertEqual(parsed["model_kwargs"], cfg["model_kwargs"])

                    bool_yaml = (
                        "model: cnn\n"
                        "compile: no\n"
                        "pretrained: off\n"
                        "wandb: yes\n"
                        "fresh: on\n"
                        "precision: no\n"
                    )
                    bp = app.parse_yaml_text(bool_yaml)
                    self.assertIs(bp["compile"], False)
                    self.assertIs(bp["pretrained"], False)
                    self.assertIs(bp["wandb"], True)
                    self.assertIs(bp["fresh"], True)
                    self.assertEqual(bp["precision"], "no")

                    with self.assertRaises(ValueError):
                        app.parse_yaml_text("- item1\n- item2\n")

    def test_tiff_plot_format_handler_timeout_and_frontend_guards(self):
        self.assertIn("tiff", app._VALID_PLOT_FORMATS)
        self.assertGreater(app.WaveDLGUIHandler.timeout, 0)
        html = self.request("/").decode()
        script = self.request("/app.js").decode()
        self.assertIn('<option value="tiff">tiff</option>', html)
        self.assertIn('onblur="onCvBlur()"', html)
        self.assertIn('id="tokenModal"', html)
        self.assertIn("clearStaleModelKwargs(", script)
        self.assertIn("submitRemoteToken(", script)
        self.assertIn("fmtFlow(", script)

        if importlib.util.find_spec("torch") is not None:
            models = app._discover_registered_models()
            self.assertIsNotNone(models)
            by_name = {m["name"]: m for m in models}
            self.assertEqual(by_name["mamba_1d"]["dims"], ["1D"])
            self.assertEqual(by_name["resnet3d_18"]["dims"], ["3D"])
            self.assertIn("field", by_name["unet_field"]["dims"])
            self.assertIn("1D", by_name["cnn"]["dims"])
            self.assertIn("3D", by_name["cnn"]["dims"])

    def test_windows_stop_uses_job_object_and_force_taskkill_fallback(self):
        from unittest.mock import MagicMock

        fake_proc = MagicMock()
        fake_proc.pid = 4321
        fake_proc.poll.return_value = None
        fake_proc.send_signal.side_effect = OSError("console unavailable")
        fake_job = MagicMock()
        fake_job.terminate.return_value = True

        with (
            patch.object(app.sys, "platform", "win32"),
            patch.object(app.signal, "CTRL_BREAK_EVENT", 1, create=True),
            patch.object(app.subprocess, "run") as mock_run,
        ):
            # Failed CTRL_BREAK_EVENT returns False without futile non-/F taskkill
            self.assertFalse(
                self.trainer._signal_process_tree(
                    fake_proc, None, "int", win_job=fake_job
                )
            )
            mock_run.assert_not_called()

            # Kill prefers TerminateJobObject when Win32 Job Object is assigned
            self.assertTrue(
                self.trainer._signal_process_tree(
                    fake_proc, None, "kill", win_job=fake_job
                )
            )
            fake_job.terminate.assert_called_once_with()
            mock_run.assert_not_called()

            # Without a Win32 Job Object, escalates directly to taskkill /F /T + proc.kill()
            self.assertTrue(
                self.trainer._signal_process_tree(fake_proc, None, "kill", win_job=None)
            )

        fake_proc.send_signal.assert_called_once_with(1)
        called_cmds = [call.args[0] for call in mock_run.call_args_list]
        self.assertEqual(called_cmds, [["taskkill", "/F", "/T", "/PID", "4321"]])
        fake_proc.kill.assert_called_once_with()
        fake_proc.terminate.assert_not_called()

    def test_restrict_workspace_blocks_alias_shadowing_and_post_config_and_toctou(self):
        outside = tempfile.TemporaryDirectory(prefix="wavedl-outside-")
        self.addCleanup(outside.cleanup)
        outside_dir = Path(outside.name).resolve()
        outside_py = outside_dir / "evil.py"
        outside_py.write_text("x = 1\n", encoding="utf-8")
        outside_npz = outside_dir / "secret.npz"
        outside_npz.write_bytes(b"")

        raw_shadow = f"model: cnn\nimport_modules: []\nimport: {outside_py}\n"
        nested_shadow = (
            f"model:\n  import: {outside_py}\nimport_modules: []\n"
            f"data_path: inside.npz\ndata:\n  data_path: {outside_npz}\n"
        )
        structured_shadow = {
            "model": "cnn",
            "import_modules": ["wavedl.models"],
            "import": str(outside_py),
        }

        with patch.object(app, "RESTRICT_WORKSPACE", True):
            # 1. Alias-shadowing bypass blocked in /api/train/start (raw YAML, nested, structured JSON, on-disk)
            for label, payload in (
                ("raw_yaml_shadow", {"raw_yaml": raw_shadow}),
                ("nested_shadow", {"raw_yaml": nested_shadow}),
                ("structured_shadow", {"config": structured_shadow}),
            ):
                with (
                    self.subTest(train_case=label),
                    self.assertRaises(HTTPError) as err,
                ):
                    self.request("/api/train/start", payload)
                self.assertEqual(err.exception.code, 400)
                self.assertIn("escapes workspace", err.exception.read().decode())
                err.exception.close()

            disk_cfg = self.root / "shadow.yaml"
            disk_cfg.write_text(raw_shadow, encoding="utf-8")
            with self.assertRaises(HTTPError) as disk_err:
                self.request("/api/train/start", {"path": "shadow.yaml"})
            self.assertEqual(disk_err.exception.code, 400)
            self.assertIn("escapes workspace", disk_err.exception.read().decode())
            disk_err.exception.close()

            # 2. POST /api/config enforces workspace confinement for both raw_yaml and structured config
            blocked_target = self.root / "blocked.yaml"
            for label, payload in (
                ("config_raw_shadow", {"path": "blocked.yaml", "raw_yaml": raw_shadow}),
                (
                    "config_structured_shadow",
                    {"path": "blocked.yaml", "config": structured_shadow},
                ),
                (
                    "config_outside_data",
                    {
                        "path": "blocked.yaml",
                        "config": {"model": "cnn", "data_path": str(outside_npz)},
                    },
                ),
            ):
                with (
                    self.subTest(config_case=label),
                    self.assertRaises(HTTPError) as cfg_err,
                ):
                    self.request("/api/config", payload)
                self.assertEqual(cfg_err.exception.code, 400)
                self.assertIn("escapes workspace", cfg_err.exception.read().decode())
                cfg_err.exception.close()
                self.assertFalse(blocked_target.exists())

            # Valid in-workspace POST /api/config still succeeds
            ok_res = json.loads(
                self.request(
                    "/api/config",
                    {
                        "path": "safe.yaml",
                        "config": {"model": "cnn", "data_path": "train.npz"},
                    },
                )
            )
            self.assertTrue(ok_res["ok"])
            self.assertTrue((self.root / "safe.yaml").is_file())

            # 3. On-disk validation occurs atomically inside TRAINER.start() under _start_lock
            lock_held_during_validate = []
            orig_validate = app._validate_workspace_config

            def spy_validate(cfg):
                # Non-blocking acquisition from a sibling thread fails iff _start_lock is held
                acquired = []

                def probe():
                    got = self.trainer._start_lock.acquire(blocking=False)
                    if got:
                        self.trainer._start_lock.release()
                    acquired.append(got)

                t = threading.Thread(target=probe)
                t.start()
                t.join(timeout=5)
                lock_held_during_validate.append(acquired == [False])
                return orig_validate(cfg)

            with (
                patch.object(
                    app, "_validate_workspace_config", side_effect=spy_validate
                ),
                self.assertRaises(ValueError),
            ):
                self.trainer.start(config_path=disk_cfg, yaml_text=None)
            self.assertEqual(lock_held_during_validate, [True])

    def test_stdlib_yaml_root_flow_mapping_and_unsupported_syntax_rejection(self):
        outside = tempfile.TemporaryDirectory(prefix="wavedl-outside-flow-")
        self.addCleanup(outside.cleanup)
        outside_py = (Path(outside.name).resolve() / "evil.py").as_posix()
        outside_npz = (Path(outside.name).resolve() / "secret.npz").as_posix()

        flow_payload = json.dumps({"model": "cnn", "import": outside_py})
        multiline_flow = (
            "# leading comment\n"
            "{\n"
            '  "model": "cnn",\n'
            f'  "data": {{"data_path": "{outside_npz}"}}\n'
            "}\n"
        )
        valid_flow = '{"model": "cnn", "precision": "no", "lr": 1e-4}'

        with patch.object(app, "_pyyaml", None):
            parsed_valid = app.parse_yaml_text(valid_flow)
            self.assertEqual(parsed_valid["model"], "cnn")
            self.assertEqual(parsed_valid["precision"], "no")
            self.assertAlmostEqual(parsed_valid["lr"], 1e-4)

            parsed_flow = app.parse_yaml_text(flow_payload)
            self.assertEqual(parsed_flow["import"], outside_py)

            parsed_multi = app.parse_yaml_text(multiline_flow)
            self.assertEqual(parsed_multi["data_data_path"], outside_npz)

            # Root flow payloads with escaping paths must be blocked by --restrict-workspace
            with patch.object(app, "RESTRICT_WORKSPACE", True):
                for label, raw_doc in (
                    ("single_line_flow", flow_payload),
                    ("multiline_nested_flow", multiline_flow),
                ):
                    with (
                        self.subTest(flow_case=label),
                        self.assertRaises(HTTPError) as err,
                    ):
                        self.request("/api/train/start", {"raw_yaml": raw_doc})
                    self.assertEqual(err.exception.code, 400)
                    self.assertIn("escapes workspace", err.exception.read().decode())
                    err.exception.close()

            # Unsupported YAML syntax that PyYAML would interpret differently must raise ValueError
            for bad_yaml in (
                '["model", "cnn"]\n',
                "---\nmodel: cnn\n",
                "model: cnn\n...\n",
                "%YAML 1.2\nmodel: cnn\n",
                "%TAG !e! tag:example.com,2000:\nmodel: cnn\n",
                "base: &a evil.py\nimport: *a\n",
                "import: [*a]\n",
                "<<: {import: evil.py}\n",
                "import: |\n  evil.py\n",
                '{"model": "cnn"} {"import": "evil.py"}\n',
            ):
                with self.subTest(bad_yaml=bad_yaml), self.assertRaises(ValueError):
                    app.parse_yaml_text(bad_yaml)

    def test_stdlib_yaml_rejects_non_json_escapes_and_handles_utf8_bom(self):
        outside = tempfile.TemporaryDirectory(prefix="wavedl-outside-esc-")
        self.addCleanup(outside.cleanup)
        outside_py = (Path(outside.name).resolve() / "evil.py").as_posix()

        with patch.object(app, "_pyyaml", None):
            # Valid JSON double-quoted escapes, single quotes, and leading BOM continue working
            valid_yaml = (
                "\ufeffmodel: cnn\n"
                'data_path: "C:\\\\data\\\\file.npz"\n'
                'run_name: "a\\"b\\nc\\td\\u0061"\n'
                "'project_name': 'it''s ok'\n"
            )
            parsed = app.parse_yaml_text(valid_yaml)
            self.assertEqual(parsed["model"], "cnn")
            self.assertEqual(parsed["data_path"], r"C:\data\file.npz")
            self.assertEqual(parsed["run_name"], 'a"b\nc\tda')
            self.assertEqual(parsed["project_name"], "it's ok")

            # Non-JSON double-quoted escapes and interior BOMs fail closed in parse_yaml_text()
            for bad_yaml in (
                f'model: cnn\n"\\x69mport": {outside_py}\n',
                f'model: cnn\n"\\U00000069mport": {outside_py}\n',
                'model: cnn\nimport: "\\x2foutside\\x2fevil.py"\n',
                'model: cnn\nimport: ["\\x2foutside\\x2fevil.py"]\n',
                f'{{"model": "cnn", "\\x69mport": "{outside_py}"}}\n',
                'model: cnn\n"\\0": bad\n',
                f"model: cnn\n\ufeffimport: {outside_py}\n",
                f"\ufeff\ufeffimport: {outside_py}\n",
                f'{{"model": "cnn", "\ufeffimport": "{outside_py}"}}\n',
            ):
                with self.subTest(parse_reject=bad_yaml), self.assertRaises(ValueError):
                    app.parse_yaml_text(bad_yaml)

            # Under --restrict-workspace, all escape and BOM smuggling vectors are blocked
            blocked_target = self.root / "blocked_esc.yaml"
            with patch.object(app, "RESTRICT_WORKSPACE", True):
                cases = (
                    ("hex_key", f'model: cnn\n"\\x69mport": {outside_py}\n', "escape"),
                    (
                        "unicode8_key",
                        f'model: cnn\n"\\U00000069mport": {outside_py}\n',
                        "escape",
                    ),
                    (
                        "hex_value",
                        'model: cnn\nimport: "\\x2foutside\\x2fevil.py"\n',
                        "escape",
                    ),
                    (
                        "flow_hex_key",
                        f'{{"model": "cnn", "\\x69mport": "{outside_py}"}}\n',
                        "escape",
                    ),
                    (
                        "json_u_escape_key",
                        f'model: cnn\n"\\u0069mport": {outside_py}\n',
                        "escapes workspace",
                    ),
                    ("bom_block", f"\ufeffimport: {outside_py}\n", "escapes workspace"),
                    (
                        "bom_flow",
                        f"\ufeff{{model: cnn, import: {outside_py}}}\n",
                        "escapes workspace",
                    ),
                    (
                        "interior_bom",
                        f"model: cnn\n\ufeffimport: {outside_py}\n",
                        "BOM",
                    ),
                )
                for label, raw_doc, expected_msg in cases:
                    for endpoint, payload in (
                        (
                            "/api/config",
                            {"path": "blocked_esc.yaml", "raw_yaml": raw_doc},
                        ),
                        ("/api/train/start", {"raw_yaml": raw_doc}),
                    ):
                        with (
                            self.subTest(case=label, endpoint=endpoint),
                            self.assertRaises(HTTPError) as err,
                        ):
                            self.request(endpoint, payload)
                        self.assertEqual(err.exception.code, 400)
                        self.assertIn(expected_msg, err.exception.read().decode())
                        err.exception.close()
                        self.assertFalse(blocked_target.exists())

                # On-disk UTF-8 BOM config with escaping path must also be blocked
                bom_disk = self.root / "bom_evil.yaml"
                bom_disk.write_text(f"\ufeffimport: {outside_py}\n", encoding="utf-8")
                with self.assertRaises(HTTPError) as disk_err:
                    self.request("/api/train/start", {"path": "bom_evil.yaml"})
                self.assertEqual(disk_err.exception.code, 400)
                self.assertIn("escapes workspace", disk_err.exception.read().decode())
                disk_err.exception.close()

    @staticmethod
    def _win_pid_alive(pid: int) -> bool:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.GetExitCodeProcess.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.DWORD),
        ]
        kernel32.GetExitCodeProcess.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        handle = kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        try:
            exit_code = wintypes.DWORD(0)
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == 259
        finally:
            kernel32.CloseHandle(handle)

    @unittest.skipUnless(sys.platform == "win32", "Windows Win32 Job Object test")
    def test_windows_stop_kills_dead_leader_orphan_via_job_object(self):
        import subprocess
        import time

        child_pid_file = self.root / "child_pid.txt"
        child_code = (
            "import os, pathlib, time; "
            f"pathlib.Path({str(child_pid_file)!r}).write_text(str(os.getpid())); "
            "print('CHILD_READY', flush=True); "
            "time.sleep(30)"
        )
        leader_code = (
            "import subprocess, sys; "
            f"subprocess.Popen([sys.executable, '-c', {child_code!r}]); "
            "print('LEADER_EXITING', flush=True)"
        )
        self.trainer._orphan_grace_timeout = 30.0
        self.trainer.run([sys.executable, "-c", leader_code])
        self.assertIsNotNone(self.trainer._win_job)

        # Wait until child is alive holding stdout AND leader has already exited
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if (
                child_pid_file.is_file()
                and any(line == "CHILD_READY" for line in self.trainer.logs)
                and self.trainer.process.poll() is not None
            ):
                break
            time.sleep(0.05)
        self.assertTrue(child_pid_file.is_file())
        child_pid = int(child_pid_file.read_text().strip())
        self.addCleanup(
            lambda: subprocess.run(
                ["taskkill", "/F", "/PID", str(child_pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        )
        self.assertIsNotNone(self.trainer.process.poll())
        self.assertTrue(self.trainer.is_running())
        self.assertTrue(self._win_pid_alive(child_pid))

        status = self.trainer.stop(sigint_timeout=0.5, sigterm_timeout=0.5)
        self.assertFalse(status["running"])
        self.assertFalse(self.trainer.is_running())
        self.assertEqual(status["exit_code"], 0)

        kill_deadline = time.monotonic() + 5.0
        while time.monotonic() < kill_deadline and self._win_pid_alive(child_pid):
            time.sleep(0.05)
        self.assertFalse(self._win_pid_alive(child_pid))

        # Subsequent job must start and finish cleanly without being wedged
        self.trainer.run([sys.executable, "-c", "print('recovered')"])
        self.assertEqual(self.trainer.process.wait(timeout=10), 0)

    @unittest.skipUnless(sys.platform == "win32", "Windows Win32 Job Object test")
    def test_windows_stream_output_reaps_orphan_after_leader_natural_exit(self):
        import subprocess
        import time

        child_pid_file = self.root / "orphan_pid.txt"
        child_code = (
            "import os, pathlib, time; "
            f"pathlib.Path({str(child_pid_file)!r}).write_text(str(os.getpid())); "
            "print('ORPHAN_RUNNING', flush=True); "
            "time.sleep(30)"
        )
        leader_code = (
            "import subprocess, sys; "
            f"subprocess.Popen([sys.executable, '-c', {child_code!r}]); "
            "print('LEADER_DONE', flush=True)"
        )
        self.trainer._orphan_grace_timeout = 0.4
        self.trainer.run([sys.executable, "-c", leader_code])

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and self.trainer.is_running():
            time.sleep(0.05)
        self.assertFalse(self.trainer.is_running())
        self.assertEqual(self.trainer.exit_code, 0)
        if child_pid_file.is_file():
            child_pid = int(child_pid_file.read_text().strip())
            self.addCleanup(
                lambda: subprocess.run(
                    ["taskkill", "/F", "/PID", str(child_pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
            )
            kill_deadline = time.monotonic() + 5.0
            while time.monotonic() < kill_deadline and self._win_pid_alive(child_pid):
                time.sleep(0.05)
            self.assertFalse(self._win_pid_alive(child_pid))

    def test_main_restores_signal_handlers_after_trainer_stop(self):
        events: list[str] = []
        installed_handlers: dict[int, object] = {}
        prev_handler = object()

        def fake_signal(signum, handler):
            if handler is prev_handler:
                events.append(f"restore:{signum}")
            else:
                events.append(f"install:{signum}")
                installed_handlers[signum] = handler
            return prev_handler

        class FakeServer:
            server_port = 7860

            def __init__(self, _addr, _handler):
                self.shutdown_calls = 0

            def serve_forever(self):
                # Trigger shutdown signal twice to verify idempotency and teardown order
                handler = installed_handlers[app.signal.SIGTERM]
                handler(app.signal.SIGTERM, None)
                handler(app.signal.SIGTERM, None)

            def shutdown(self):
                self.shutdown_calls += 1
                events.append("server.shutdown")

            def server_close(self):
                events.append("server.close")

        with (
            patch.object(sys, "argv", ["wavedl-gui", "--no-browser"]),
            patch.object(app, "ThreadingHTTPServer", FakeServer),
            patch.object(app, "_find_free_port", return_value=7860),
            patch.object(app.signal, "signal", side_effect=fake_signal),
            patch.object(self.trainer, "is_running", return_value=True),
            patch.object(
                self.trainer,
                "stop",
                side_effect=lambda: events.append("trainer.stop"),
            ),
        ):
            rc = app.main()

        self.assertEqual(rc, 0)
        stop_idx = events.index("trainer.stop")
        close_idx = events.index("server.close")
        restore_idx = events.index(f"restore:{app.signal.SIGTERM}")
        self.assertLess(stop_idx, close_idx)
        self.assertLess(close_idx, restore_idx)

    def test_frontend_sticky_pretrained_reset_verify_path_auth_and_config_comment(self):
        script = self.request("/app.js").decode()
        self.assertIn("function modelSupportsPretrained(", script)
        self.assertIn("function clearUnsupportedPretrained(", script)

        choose_match = re.search(
            r"function chooseModel\(name\)\s*\{.*?\n\}", script, re.DOTALL
        )
        self.assertIsNotNone(choose_match)
        self.assertIn("clearUnsupportedPretrained(name)", choose_match.group(0))

        input_match = re.search(
            r"function onModelInput\(\)\s*\{.*?\n\}", script, re.DOTALL
        )
        self.assertIsNotNone(input_match)
        self.assertIn("clearUnsupportedPretrained(state.model)", input_match.group(0))

        validate_match = re.search(
            r"function validateTrainingConfig\(cfg\)\s*\{.*?\n\}", script, re.DOTALL
        )
        self.assertIsNotNone(validate_match)
        self.assertIn(
            "modelSupportsPretrained(cfg.model) === false", validate_match.group(0)
        )

        verify_match = re.search(
            r"async function verifyDataPath\(pathStr, generation\)\s*\{.*?\n\}",
            script,
            re.DOTALL,
        )
        self.assertIsNotNone(verify_match)
        self.assertIn("handleAuthFailure(res)", verify_match.group(0))

        config_template = (
            Path(__file__).resolve().parents[1] / "configs/config.yaml"
        ).read_text(encoding="utf-8")
        self.assertNotIn("ignored otherwise", config_template)
        self.assertIn("rejected otherwise", config_template)

    def test_parse_allowed_hosts_supports_ipv6_and_rejects_malformed(self):
        parsed = app._parse_allowed_hosts(
            "2001:db8::1, [fe80::1], 192.168.1.50, GPU-Node.Local"
        )
        self.assertEqual(
            parsed, {"2001:db8::1", "fe80::1", "192.168.1.50", "gpu-node.local"}
        )
        for bad in ("myhost:7860", "2001:db8::1:xyz", "user@myhost", "http://a.com"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                app._parse_allowed_hosts(bad)

    def test_stream_output_reaps_chatty_orphan_after_leader_exit(self):
        if os.name != "posix":
            self.skipTest("POSIX process-group test")
        import time

        self.trainer._orphan_grace_timeout = 0.4
        child_code = (
            "import time\\n"
            "for _ in range(200):\\n"
            '    print("tick", flush=True)\\n'
            "    time.sleep(0.05)"
        )
        script = (
            "import subprocess, sys; "
            f"subprocess.Popen([sys.executable, '-c', '{child_code}']); "
            "print('LEADER_DONE', flush=True)"
        )
        self.trainer.run([sys.executable, "-c", script])
        pgid = self.trainer._pgid
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and self.trainer.is_running():
            time.sleep(0.05)
        self.assertFalse(self.trainer.is_running())
        self.assertEqual(self.trainer.exit_code, 0)
        with self.assertRaises(ProcessLookupError):
            os.killpg(pgid, 0)


if __name__ == "__main__":
    unittest.main()
