"""MiniMax uses the launch runner and the normal named profile."""
import hashlib
import json
import os
from pathlib import Path
import struct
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

    def test_launch_shows_actual_layer_order(self):
        from strata_cli.launch.cmd import roles_line
        s = settings.LaunchSettings(family=bundles.FAMILY, gpus=[1, 0])
        self.assertEqual(roles_line(s, self.cat), "Layer GPUs in --gpu order 1,0")
        s.extra = {"--peer-device": "1"}
        self.assertEqual(roles_line(s, self.cat), "Layer GPUs in --gpu order 1  Helper GPUs 0")

    def test_component(self):
        from strata_control import shape_engine, updater
        shape = "minimax_m2"
        name = "strata-minimax-m2"
        self.assertIn(shape, shape_engine.CUSTOM_SHAPES)
        self.assertEqual(shape_engine.component_id(shape), name)
        self.assertEqual(shape_engine.exe_name(shape, target="linux-x86_64"), name)
        self.assertEqual(shape_engine.exe_name(shape, target="windows-x86_64"), name + ".exe")
        self.assertEqual(updater._config_component_id({"exe": r"D:\Engines\strata-minimax-m2.EXE"}), name)
        self.assertEqual(updater._config_component_id({"arch": "minimax-m2", "exe": "component:strata-engine"}), name)
        for program in (name, "strata", "strata-ling32", name + "-probe"):
            with mock.patch("subprocess.run", return_value=mock.Mock(
                    returncode=0, stdout=program + " 0.1.81\n")) as run:
                ok, _ = shape_engine._test_start(self.root / name, shape=shape)
                self.assertEqual(ok, program == name)
                self.assertEqual(run.call_args[0][0][1:], ["--version"])

    def test_cpu_placement(self):
        args = ["--family", "minimax-m2", "--model-path", str(self.root), "--plan"]
        config = self.cli(*args, "--set", "pool-workers=auto", "--set", "pool-cores=2-14:2",
                          "--set", "pool-tasks=36", "--set", "aux-cpus=auto", "--set", "host-core=last",
                          "--set", "pool-affinity=all", "--set", "no-host-worker=on")["plan"]["minimax_m2"]
        for flag, value in (("--cpu-experts", "auto"), ("--pool-cores", "2-14:2"), ("--pool-tasks", "36"),
                            ("--aux-cpus", "auto"), ("--host-core", "last"), ("--pool-affinity", "all")):
            self.assertEqual(config["args"][config["args"].index(flag) + 1], value)
        self.assertIn("--no-host-worker", config["args"])
        self.cli(*args, "--set", "host-core=last", ok=False)
        self.cli(*args, "--set", "pool-workers=4", "--set", "pool-tasks=4097", ok=False)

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

    def test_opt_in_route_tail(self):
        base = ["--plan", "--model-path", str(self.root)]
        env = self.cli(*base)["plan"]["minimax_m2"]["env"]
        self.assertNotIn("STRATA_ROUTE_TAIL_SKIP", env)
        env = self.cli(*base, "--set", "STRATA_ROUTE_TAIL_SKIP=7")["plan"]["minimax_m2"]["env"]
        self.assertEqual(env["STRATA_ROUTE_TAIL_SKIP"], "7")
        self.cli(*base, "--set", "STRATA_ROUTE_TAIL_SKIP=11", ok=False)

    def test_router_weight_options_are_opt_in(self):
        base = ["--plan", "--model-path", str(self.root)]
        for option in [[], ["--expert-skip", "off"]]:
            args = self.cli(*base, *option)["plan"]["minimax_m2"]["args"]
            self.assertNotIn("--skip-tau", args)
            self.assertNotIn("--turbo-ssd", args)
        args = self.cli(*base, "--tier", "C", "--turbo-ssd", "--expert-skip", "medium",
                        "--set", "turbo-ssd-threshold=0.94")["plan"]["minimax_m2"]["args"]
        self.assertIn("--turbo-ssd", args)
        self.assertEqual(args[args.index("--turbo-ssd-threshold") + 1], "0.94")
        self.assertEqual(args[args.index("--skip-tau") + 1], "0.05")
        for bad in [["--expert-skip", "off", "--set", "skip-tau=0.25"], ["--set", "skip-tau=nan"],
                    ["--turbo-ssd", "--set", "turbo-ssd-threshold=1.1"]]:
            self.cli(*base, *bad, ok=False)

    def test_memory_budget(self):
        for tier in ("auto", "A", "B", "C"):
            plan = self.cli("--model-path", str(self.root), "--gpu", "1,0", "--plan", "--tier", tier,
                            "--vram-budget-gib", "18.5", "--ram-budget-gib", "24", "--cpu-coexec", "7",
                            "--set", "vram-elastic=on", "--set", "vram-segment-mib=128")["plan"]
            args = plan["minimax_m2"]["args"]
            self.assertIn("--vram-elastic", args)
            for flag, v in [("--tier", tier), ("--vram-mib", "18944"), ("--ram-budget-mib", "24576"),
                            ("--cpu-experts", "7"), ("--vram-segment-mib", "128")]:
                self.assertEqual(args[args.index(flag)+1], v)
        self.cli("--model-path", str(self.root), "--plan", "--vram-budget-gib", "10",
                 "--set", "vram-mib=3072", ok=False)

    def test_split_gguf(self):
        # Shard 1 can contain only metadata. Use synthetic directories with
        # tiny placeholder tensors. The native planner checks the real shapes.
        from strata_control import models

        def string(value):
            data = value.encode()
            return struct.pack("<Q", len(data)) + data

        def write(path, fields, tensors):
            data = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(fields)))
            for key, value in fields.items():
                data += string(key)
                data += (struct.pack("<II", 4, value) if isinstance(value, int)
                         else struct.pack("<I", 8) + string(value))
            for offset, (name, dtype) in enumerate(tensors.items()):
                data += string(name) + struct.pack("<IQIQ", 1, 32, dtype, offset * 32)
            path.write_bytes(data + bytes((-len(data)) % 32 + 32*len(tensors)))

        folder = self.root.parent / "raw"
        folder.mkdir()
        a, b = [folder / f"model-{i:05d}-of-00002.gguf" for i in (1, 2)]
        tensors = {"token_embd.weight": 8, "output.weight": 14}
        tensors.update({f"blk.{i}.attn_{role}.weight": 8
                        for i in range(62) for role in ("q", "k", "v", "output")})
        split = {"split.count": 2, "split.tensors.count": len(tensors)}
        write(a, {**split, "split.no": 0, "general.architecture": bundles.FAMILY,
                  "minimax-m2.block_count": 62, "minimax-m2.embedding_length": 3072,
                  "minimax-m2.expert_count": 256, "minimax-m2.expert_used_count": 8,
                  "tokenizer.ggml.pre": bundles.FAMILY, "tokenizer.chat_template": "template"}, {})
        self.assertRaisesRegex(ValueError, "incomplete", bundles.read, str(a))
        write(b, {**split, "split.no": 1}, tensors)
        preview = models.plan_import(str(folder))
        self.assertEqual((preview["file_kind"], preview["file_count"]), ("gguf", 2))
        self.assertEqual(preview["total_bytes"], a.stat().st_size + b.stat().st_size)
        self.assertEqual(preview["setup_path"], str(a.resolve()))
        for path in (a, b, folder):
            plan = self.cli("--plan", "--model-path", str(path), "--gpu", "0,1")["plan"]
            args = plan["minimax_m2"]["args"]
            self.assertEqual(args[:2], ["--model", str(a.resolve())])
            self.assertEqual(plan["settings"]["model_path"], str(a.resolve()))
            self.assertIn("--adaptive", args)
            self.assertNotIn("--rp-cache", args)
            self.assertNotIn("--cache-order", args)
        write(b, {**split, "split.no": 0}, tensors)
        self.assertRaisesRegex(ValueError, "split metadata", bundles.read, str(a))
        write(b, {**split, "split.no": 1}, {**tensors, "output.weight": 10})
        self.assertRaisesRegex(ValueError, "Q6_K", bundles.read, str(b))
        write(folder / "other.gguf", {"general.architecture": bundles.FAMILY}, {})
        self.assertRaisesRegex(ValueError, "Multiple MiniMax", bundles.read, str(folder))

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

    @unittest.skipUnless(sys.platform.startswith(("linux", "win32")), "source engine")
    def test_profile(self):
        from strata_control import profiles
        s = settings.LaunchSettings(name="my-minimax", family=bundles.FAMILY, model=bundles.MODEL,
                                    model_path=str(self.root), engine_path=sys.executable, parallel=2,
                                    extra={"--idle-unload": "120", "--suffix-draft": "4"}, thinking="off")
        r = runner.Runner(s, catalog=self.cat)
        self.assertTrue(r.tuning_applies())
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

    def test_only_a_managed_url_fetches_a_manifest(self):
        with mock.patch.object(bundles.netpolicy, "open_url") as fetch:
            self.assertIsNone(bundles.read(str(self.root)).url)
            with self.assertRaises(ValueError):
                bundles.read(URL)
            fetch.assert_not_called()
            response = fetch.return_value.__enter__.return_value
            response.geturl.return_value = URL
            response.read.return_value = json.dumps(self.meta).encode()
            self.assertEqual(bundles.read(URL, self.root).url, URL)
            fetch.assert_called_once_with(bundles.netpolicy.urlopen, URL)
            response.read.assert_called_once_with((1 << 20) + 1)
            response.geturl.return_value = "http://example.invalid/rp/model.json"
            with self.assertRaisesRegex(ValueError, "HTTPS"):
                bundles.read(URL, self.root)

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
        with mock.patch.object(minimax, "config", side_effect=test_config), mock.patch("sys.platform", "win32"):
            response = tools.call("strata_install", {**args, "confirm": True})
        self.assertEqual(response["install"]["run_id"], minimax_install.identifier(self.root))
        self.assertEqual(response["install"]["run_id"], minimax_install.identifier(directory / ".." / self.root.name))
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
