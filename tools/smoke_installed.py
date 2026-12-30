"""Exercise an installed wheel from outside its source checkout."""

import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import threading
from http.server import ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import torch

import wavedl
from wavedl.gui import app as gui_app
from wavedl.models import build_model
from wavedl.utils import SpatialTargetScaler


def main():
    checkout = Path(__file__).resolve().parents[1]
    if checkout / "src" in Path(wavedl.__file__).resolve().parents:
        raise RuntimeError(
            f"wavedl imported from source checkout instead of installed wheel: {wavedl.__file__}"
        )
    model = build_model("cnn", in_shape=(32,), out_size=2).eval()
    with torch.no_grad():
        out_shape = tuple(model(torch.zeros(2, 1, 32)).shape)
    if out_shape != (2, 2):
        raise RuntimeError(f"Unexpected CNN forward output shape: {out_shape}")
    values = np.arange(32, dtype=np.float32).reshape(2, 1, 4, 4)
    scaler = SpatialTargetScaler().fit(values)
    np.testing.assert_allclose(
        scaler.inverse_transform(scaler.transform(values)), values, atol=1e-5
    )
    gui_resources = files("wavedl.gui")
    for asset_name in ("index.html", "style.css", "app.js"):
        if not gui_resources.joinpath(asset_name).is_file():
            raise RuntimeError(f"Packaged wavedl.gui/{asset_name} is missing")
    server = ThreadingHTTPServer(("127.0.0.1", 0), gui_app.WaveDLGUIHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_port}"
        with urlopen(f"{base_url}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        if "WaveDL" not in html:
            raise RuntimeError("GUI index page did not render expected HTML")
        for asset_path, expected_ctype in (
            ("/style.css", "text/css"),
            ("/app.js", "text/javascript"),
        ):
            with urlopen(f"{base_url}{asset_path}", timeout=5) as resp:
                body = resp.read()
                if not body.strip():
                    raise RuntimeError(f"GUI asset {asset_path} returned empty body")
                ctype = resp.headers.get("Content-Type", "")
                if expected_ctype not in ctype:
                    raise RuntimeError(
                        f"Unexpected Content-Type for {asset_path}: {ctype!r}"
                    )
        token_match = re.search(r'<meta name="wavedl-token" content="([^"]+)"', html)
        if not token_match or token_match.group(1) != gui_app.SESSION_TOKEN:
            raise RuntimeError("GUI index page missing expected session token")
        try:
            with urlopen(f"{base_url}/api/info", timeout=5):
                raise RuntimeError("Unauthenticated /api/info should be rejected")
        except HTTPError as err:
            if err.code != 403:
                raise RuntimeError(
                    f"Expected 403 for unauthenticated /api/info, got {err.code}"
                ) from err
        req = Request(
            f"{base_url}/api/info",
            headers={"X-WaveDL-Token": token_match.group(1)},
        )
        with urlopen(req, timeout=5) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        if "workspace_root" not in info:
            raise RuntimeError(f"Unexpected /api/info payload: {info}")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    env = os.environ.copy()
    scripts_dir = sysconfig.get_path("scripts")
    if scripts_dir:
        env["PATH"] = f"{scripts_dir}{os.pathsep}{env.get('PATH', '')}"
    for module in ("train", "test", "hpo", "gui"):
        subprocess.run(
            [sys.executable, "-m", f"wavedl.{module}", "--help"],
            check=True,
            env=env,
        )
    for command in (
        "wavedl-train",
        "wavedl-hpc",
        "wavedl-test",
        "wavedl-hpo",
        "wavedl-gui",
    ):
        resolved = shutil.which(command, path=env.get("PATH"))
        if resolved is None:
            raise RuntimeError(
                f"Installed console script '{command}' not found on PATH: {env.get('PATH')}"
            )
        subprocess.run([resolved, "--help"], check=True, env=env)


if __name__ == "__main__":
    main()
