"""MiniMax uses the launch runner and the normal named profile."""
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

from tests.terminal.launch_support import HW_2X16, Home, catalog, run_cli
from strata_cli.launch import runner, settings, store
from strata_control import minimax_bundle as bundles

URL = "https://example.invalid/rp/model.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


class MiniMaxLaunch(unittest.TestCase):
    def setUp(self):
        home = Home()
        home.__enter__()
        self.addCleanup(home.__exit__)
        self.root = home.base / "my model"
        self.root.mkdir()
        self.assets = {"small.m2rp": b"test", "small.order": b"order", "chat_template.jinja": b"tpl",
                       "tokenizer.json": b"{}", "LICENSE-MiniMax": b"stuff"}
        self.meta = {"name": "my-model", "context": 8192, "file_bytes": 4, "model": "small.m2rp",
                     "order": "small.order", "sha256": {k: sha(v) for k, v in self.assets.items()}}
        self.meta["sha256"]["launch.py"] = sha(b"ignored")
        for k, v in self.assets.items():
            (self.root / k).write_bytes(v)
        (self.root / "model.json").write_text(json.dumps(self.meta))
        self.cat = catalog(HW_2X16)

    def cli(self, *args, ok=True):
        with mock.patch("strata_cli.launch.catalog.Catalog", return_value=self.cat):
            code, out, err = run_cli(["launch", "--output", "json", *args])
        self.assertEqual(code == 0, ok, (out, err))
        self.assertEqual(json.loads(out)["ok"], ok)
        return json.loads(out)

    def test_plan(self):
        with mock.patch.dict(os.environ, {"M2_PRIVATE_KEY": "test-launch-private-key"}):
            result = self.cli("--family", "minimax-m2", "--model-path", str(self.root), "--plan", "--kv", "k8v4",
                              "--gpu", "1,0", "--thinking", "off", "--parallel", "2", "--set", "cpu-experts=auto",
                              "--set", "prefill-pipe=auto", "--api-key-env", "M2_PRIVATE_KEY", "--save-preset", "try")
        self.assertNotIn("test-launch-private-key", str(result))
        plan = result["plan"]
        self.assertEqual(plan["model"]["title"], "my-model")
        self.assertEqual(plan["download"]["gb"], 0)
        self.assertFalse(any("Ling" in w for w in plan["warnings"]))
        config = plan["minimax_m2"]
        self.assertEqual(config["gpu"], [1, 0])
        for flag, value in (("--parallel", "2"), ("--kv", "k8v4"), ("--context", "8192"),
                            ("--cpu-experts", "auto"), ("--prefill-pipe", "auto")):
            self.assertEqual(config["args"][config["args"].index(flag) + 1], value)
        self.assertIsNone(store.load("try", missing_ok=True))
        self.assertFalse((runner.launch_dir(create=False) / "try.json").exists())

    def test_auto_detect_and_roles(self):
        for entry in ["small.m2rp", "model.json", ""]:
            plan = self.cli("--plan", "--model-path", str(self.root / entry), "--gpu-roles", "0=helper,1=main",
                            "--set", "decode-graph=off", "--kv", "fp16")["plan"]
            self.assertEqual(plan["model"]["family"], bundles.FAMILY)
            self.assertEqual(plan["minimax_m2"]["gpu"], [1, 0])
            args = plan["minimax_m2"]["args"]
            self.assertIn("f16", args)
            self.assertNotIn("--decode-graph", args)
            self.assertIn("--expert-cache-device1", args)

    def test_errors(self):
        for options in [[], ["--model-path", str(self.root), "--parallel", "9"],
                        ["--model-path", str(self.root), "--vision", "gpu"],
                        ["--model-path", str(self.root), "--set", "not-an-engine-option=123"],
                        ["--model-path", str(self.root), "--set", "exe=/bad"],
                        ["--model-path", "http://example.invalid/model.json"]]:
            with self.subTest(opts=options):
                self.cli("--plan", "--family", bundles.FAMILY, *options, ok=False)
        (self.root / "small.m2rp").write_bytes(b"broken")
        self.cli("--plan", "--model-path", str(self.root), ok=False)

    @unittest.skipUnless(sys.platform.startswith("linux"), "source engine")
    def test_profile(self):
        from strata_control import profiles
        s = settings.LaunchSettings(name="my-minimax", family=bundles.FAMILY, model=bundles.MODEL,
                                    model_path=str(self.root), engine_path=sys.executable, parallel=2,
                                    extra={"--idle-unload": "120", "--suffix-draft": "4"}, thinking="off")
        r = runner.Runner(s, catalog=self.cat)
        with mock.patch.object(r, "ensure_engine", side_effect=AssertionError("component engine")):
            r.run(start=False)
        profile, _ = profiles.load("launch-my-minimax")
        self.assertNotIn("parallel", profile["overrides"])
        saved = json.loads(Path(profile["source_config"]).read_text())
        self.assertEqual(saved["arch"], bundles.FAMILY)
        self.assertEqual(saved["gpu_order"], "as_given")
        self.assertEqual(saved["gpu"], [0, 1])
        self.assertEqual(saved["reasoning_effort"], "none")
        self.assertEqual(saved["idle_unload_s"], 120)
        self.assertIn("--parallel", saved["args"])
        self.assertNotIn("--batch", saved["args"])
        self.assertEqual(store.load(store.save(s).name).family, bundles.FAMILY)

    def test_download_data_only_verify_and_reuse(self):
        def fetch(url, limit):
            if url == URL:
                return json.dumps(self.meta).encode()
            return self.assets[url.split("/")[-1]]

        def download(url, to, expect):
            self.assertEqual(expect, (4, sha(b"test")))
            to.write_bytes(self.assets["small.m2rp"])

        setup = mock.Mock()
        setup.download.side_effect = download
        with mock.patch.object(bundles, "_get", side_effect=fetch):
            bundle = bundles.read(URL, self.root)
            self.assertFalse(bundle.root.exists())
            self.assertFalse(bundle.ready())
            bundle.install(setup, mock.Mock())
            self.assertTrue(bundle.ready())
            self.assertFalse((bundle.root / "launch.py").exists())
            bundle.install(setup, mock.Mock())
            setup.download.assert_called_once()
            (bundle.root / "small.m2rp").write_bytes(b"evil")
            self.assertFalse(bundle.ready())
            (bundle.root / "small.order").write_bytes(b"corrupt")
            self.assets["small.order"] = b"changed"
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                bundle.install(setup, mock.Mock())

    def test_local_preview_and_registration(self):
        from tools.strata_mcp import Strata, Tools
        from strata_control import minimax_install, models

        check = models.plan_import(str(self.root))
        self.assertEqual(check["file_kind"], "m2rp")
        self.assertEqual(check["candidate_selection"]["family"], bundles.FAMILY)
        directory = self.root.parent / "install"
        directory.mkdir(exist_ok=True)
        owner = Strata(directory, Path(__file__).resolve().parents[2])
        tools = Tools(owner)
        args = dict(family=bundles.FAMILY, model=bundles.MODEL, gguf_dir=str(self.root),
                    gpus="1,0", context=8192, kv="int8")
        plan = tools.call("strata_install", args)
        self.assertEqual(plan["plan"]["download_gb"], 0)
        self.assertFalse(owner.configs())

        # A fake source executable stands in for the optional CUDA build.
        from strata_cli.launch import minimax
        make = minimax.config
        def test_config(*a, **kw):
            return {**make(*a, **kw), "exe": sys.executable}
        with mock.patch.object(minimax, "config", side_effect=test_config), mock.patch("sys.platform", "linux"):
            response = tools.call("strata_install", {**args, "confirm": True})
        self.assertEqual(response["install"]["run_id"], minimax_install.identifier(self.root))
        file, = owner.configs()
        row = owner.describe_config(file)
        self.assertTrue(row["ready"])
        self.assertEqual((row["gpu"], row["context"], row["kv"]), ([1, 0], 8192, "int8"))
        self.assertFalse(row["settings_epoch"]["stale"])
        self.assertEqual(row["base_family"], bundles.FAMILY)
        self.assertEqual([x["path"] for x in owner.removal_plan(file)["remove"]], [str(file)])
        (self.root / "small.order").unlink()
        self.assertFalse(owner.describe_config(file)["ready"])

    def test_status_one_json_document(self):
        with mock.patch("strata_cli.launch.cmd.running_launches", return_value=[{"name": "m2", "state": "ready", "url": "local"}]):
            self.assertEqual(self.cli("--status")["running"][0]["name"], "m2")

    def test_invalid_manifest(self):
        for name in ("../bad.m2rp", "/bad.m2rp", "//evil.invalid/a.m2rp", "cache?key=.m2rp"):
            invalid = {**self.meta, "model": name, "sha256": {**self.meta["sha256"], name: "1"*64}}
            with mock.patch.object(bundles, "_get", return_value=json.dumps(invalid).encode()):
                with self.assertRaisesRegex(ValueError, "safe filenames"):
                    bundles.read(URL, self.root)
        for url in ("file:///tmp/model.json", URL + "?secret=1", URL.replace("https://", "https://pass@")):
            with self.assertRaises(ValueError):
                bundles.read(url, self.root)
