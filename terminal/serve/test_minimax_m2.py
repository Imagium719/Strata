"""Strata's M2.7 adapter, without weights or CUDA."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import minimax_dialect, minimax_m2_kind as m2, server
from strata_cli import minimax_m2_cmd as launcher


class MiniMax(unittest.TestCase):
    def test_saved_tuning_applied_at_server_start(self):
        class StartupChecked(Exception):
            pass

        cfg = {"arch": "minimax-m2", "exe": m2.EXE, "args": ["--model", "test.m2rp"]}
        tuned = {**cfg, "args": [*cfg["args"], "--decode-graph"]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            with patch.object(server, "apply_saved_tuning", return_value=tuned) as apply, \
                    patch.object(server, "lift_reasoning_effort_arg", side_effect=StartupChecked) as ready:
                with self.assertRaises(StartupChecked):
                    server.main(["--engine", "strata", "--config", str(path)])
                apply.assert_called_once_with(cfg)
                ready.assert_called_once_with(tuned)
                self.assertIn("--decode-graph", server.engine_args(tuned))

    def test_profile(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("m.m2rp", "priority.order", "tokenizer.json", "chat_template.jinja"):
                (root / name).touch()
            data = dict(model="m.m2rp", order="priority.order", name="rp", file_bytes=0, context=8192)
            (root / "model.json").write_text(json.dumps(data), encoding="utf-8")
            parser = argparse.ArgumentParser()
            launcher.add_parser(parser.add_subparsers())
            a = parser.parse_args(["minimax-m2", "--model-path", folder, "--gpu", "4,5"])
            cfg = launcher.config(a)
            self.assertEqual(cfg["gpu"], [4, 5])
            self.assertEqual(Path(cfg["exe"]).name, m2.EXE)
            self.assertNotEqual(Path(cfg["exe"]).parent, root)
            args = server.engine_args(cfg)
            self.assertEqual(args[:2], ["--model", str(root.resolve() / "m.m2rp")])
            self.assertIn("--prefill-batch", args)
            self.assertNotIn("--batch", args)
            self.assertIsNone(server.mtp_retry_args(cfg, cfg["exe"]))
            self.assertNotIn("--cpu-experts", args)
            self.assertNotIn("--decode-graph", args)
            self.assertIn("--adaptive", args)
            self.assertIn("--rp-cache", args)
            fixed = parser.parse_args(["minimax-m2", "--model-path", folder, "--gpu", "4,5",
                                       "--fixed-expert-cache", "--decode-graph", "--cpu-experts", "3"])
            fixed_args = [v for v in args if v not in ("--adaptive", "--rp-cache")]
            self.assertEqual(server.engine_args(launcher.config(fixed)),
                             fixed_args + ["--decode-graph", "--cpu-experts", "3"])
            a = parser.parse_args(["minimax-m2", "--model-path", folder, "--gpu", "4,5", "--decode-graph"])
            self.assertEqual(server.engine_args(launcher.config(a)), args + ["--decode-graph"])
            a.cpu_expert_kib = 1024
            with self.assertRaises(ValueError):
                launcher.config(a)
            a.cpu_experts = 0
            with self.assertRaises(ValueError):
                launcher.config(a)
            a.cpu_experts = 7
            self.assertEqual(server.engine_args(launcher.config(a))[-4:],
                             ["--cpu-experts", "7", "--cpu-expert-kib", "1024"])
            a.cpu_expert_pct = 101
            with self.assertRaises(ValueError):
                launcher.config(a)
            a.cpu_expert_pct = 45
            self.assertEqual(server.engine_args(launcher.config(a))[-2:], ["--cpu-expert-pct", "45"])
            a.pcie_frac = "auto"
            with self.assertRaises(ValueError):
                launcher.config(a)
            for size in ("auto", "auto:2048", "8192"):
                setting = parser.parse_args(["minimax-m2", "--model-path", folder, "--prefill", size])
                parsed = server.engine_args(launcher.config(setting))
                self.assertEqual(parsed[parsed.index("--prefill-batch") + 1], size)
            for size in ("auto:8193", "auto:", "foo:2048", "auto:0", "8193"):
                setting.prefill_batch = size
                with self.assertRaises(ValueError):
                    launcher.config(setting)
            adapt = ["--adapt-async", "1", "--adapt-every", "1", "--adapt-swaps", "80", "--adapt-decay", "0.97"]
            a = parser.parse_args(["minimax-m2", "--model-path", folder, *adapt, "--pool-workers", "7"])
            self.assertEqual(server.engine_args(launcher.config(a))[-10:], adapt + ["--cpu-experts", "7"])
            a.adapt_decay = float("nan")
            with self.assertRaises(ValueError):
                launcher.config(a)
            opts = ["--gpu-sampler", "--cpu-experts", "auto", "--pcie-frac", "auto", "--cpu-prefill", "3", "--prefill-pipe", "auto"]
            a = parser.parse_args(["minimax-m2", "--model-path", folder, *opts])
            self.assertEqual(server.engine_args(launcher.config(a))[-len(opts):], opts)
            for invalid in ("-0.1", "1.7", "nan"):
                a.pcie_frac = invalid
                with self.assertRaises(ValueError):
                    launcher.config(a)
            a.pcie_frac = "0.44"
            a.gpu = "2,2"
            with self.assertRaises(ValueError):
                launcher.config(a)
            a.gpu = "0"
            cfg = launcher.config(a)
            extra = ["--vram-elastic", "--vram-segment-mib", "128"]
            self.assertEqual(server.engine_args(dict(cfg, vram_elastic=True, vram_segment_mib=128))[-3:], extra)
            a.vram_segment_mib = 128
            with self.assertRaises(ValueError):
                launcher.config(a)
            a.vram_elastic = True
            a.vram_reserve_mib = 96
            self.assertEqual(server.engine_args(launcher.config(a))[-5:], extra + ["--vram-reserve-mib", "96"])
            learned = root / "learned.bin"
            keys = ["--expert-profile-save", str(learned.resolve()), "--expert-profile-save-every", "0.0"]
            a.expert_profile_save_every = 0.0
            with self.assertRaises(ValueError):
                launcher.config(a)
            a.expert_profile_save = learned
            self.assertTrue(all(x in server.engine_args(launcher.config(a)) for x in keys))
            self.assertEqual(server.engine_args(dict(cfg, expert_profile_save=keys[1],
                                                     expert_profile_save_every=0.0))[-4:], keys)
            self.assertFalse(learned.exists())
            (root / "m.m2rp").write_bytes(b"truncated")
            with self.assertRaises(ValueError):
                launcher.config(a)

    def test_memory_tiers_and_batch(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("rp.m2rp", "priority.order", "tokenizer.json", "chat_template.jinja"):
                (root / name).touch()
            data = dict(model="rp.m2rp", order="priority.order", name="rp", file_bytes=0, context=8192)
            (root / "model.json").write_text(json.dumps(data), encoding="utf-8")
            parser = argparse.ArgumentParser()
            launcher.add_parser(parser.add_subparsers())

            def config(*opts):
                args = parser.parse_args(["minimax-m2", "--model-path", folder, "--gpu", "2,4,3,5", *opts])
                return launcher.config(args)

            cfg = config("--parallel", "2", "--host-expert-mib", "128", "--file-prefetch", "12",
                         "--expert-cache-device2", "auto", "--expert-cache-device3", "3500",
                         "--expert-cache-remote-placement", "layer", "--kv", "k8v4", "--kv-resident", "2048")
            args = server.engine_args(cfg)
            self.assertEqual(cfg["gpu"], [2, 4, 3, 5])
            for attr, value in (("parallel", "2"), ("host-expert-mib", "128"), ("file-prefetch", "12"),
                                ("expert-cache-device2", "auto"), ("expert-cache-device3", "3500"),
                                ("expert-cache-remote-placement", "layer"), ("kv", "k8v4"), ("kv-resident", "2048")):
                self.assertEqual(args[args.index("--"+attr)+1], value)
            self.assertNotIn("--kv8", args)
            cfg = config("--peer-device", "3", "--peer-prefill-rows", "0", "--suffix-draft", "5")
            self.assertIn("--peer-prefill-rows", cfg["args"])
            self.assertIn("--suffix-draft", cfg["args"])
            for opts in (["--parallel", "9"], ["--parallel", "2", "--slot-save-path", folder],
                         ["--file-prefetch", "4"], ["--expert-cache-device2", "auto"], ["--peer-device", "2"],
                         ["--peer-device", "3", "--expert-cache-device3", "auto"], ["--suffix-draft", "2"],
                         ["--kv-resident", "16384"], ["--peer-adapt-swaps", "1"], ["--remote-expert-opt"]):
                with self.subTest(opts=opts), self.assertRaises(ValueError):
                    config(*opts)

    def test_native_tools(self):
        lookup = {"name": "lookup", "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "n": {"type": "integer"}, "ids": {"type": "array"}}}}
        self.assertEqual(minimax_dialect.declarations([lookup]), [{"type": "function", "function": lookup}])
        begin = minimax_dialect.force_text("<tool_call>\n<function=lookup>\n")
        self.assertEqual(begin, '<minimax:tool_call>\n<invoke name="lookup">\n')
        self.assertEqual(minimax_dialect.force_text("<tool_call>\n"), "<minimax:tool_call>\n")
        answer = ('notes</think>\nChecking.\n' + begin + '<parameter name="city">成都</parameter>'
                  '<parameter name="n">5</parameter>\n<parameter name="ids">[2,3]</parameter></invoke>\n'
                  '<invoke name="lookup"><parameter name="city">Paris</parameter></invoke></minimax:tool_call>')
        for step in (1, 2, 5, 1024):
            parser = server.parser_for_template(minimax_dialect.OPEN)(
                thinking=True, tools=[lookup], declared_only=True, stream_tools=True)
            events = []
            for i in range(0, len(answer), step):
                events.extend(parser.feed(answer[i:i+step]))
            events.extend(parser.finish("stop"))
            calls = [e.call for e in events if e.kind == "tool_call"]
            self.assertEqual([c.name for c in calls], ["lookup", "lookup"])
            self.assertEqual([c.arguments for c in calls], [
                {"city": "成都", "n": 5, "ids": [2, 3]}, {"city": "Paris"}])
            self.assertEqual("".join(e.text for e in events if e.kind == "content").strip(), "Checking.")
            self.assertEqual("".join(e.text for e in events if e.kind == "reasoning").strip(), "notes")

    def test_mixed_tool_tags(self):
        tool = {"name": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}
        for opener in ("<tool_call>", "<minimax:tool_call>"):
            for end in ("</minimax:tool_call>", "</tool_call>"):
                answer = (opener + '\n<invoke name="weather">\n<parameter name="city">上海</parameter>\n'
                          '</invoke>\n' + end)
                parser = server.parser_for_template(minimax_dialect.OPEN)(
                    thinking=False, tools=[tool], declared_only=True, stream_tools=True)
                events = [e for ch in answer for e in parser.feed(ch)] + parser.finish("stop")
                self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [{"city": "上海"}])
                self.assertFalse("".join(e.text for e in events if e.kind == "content").strip())

    def test_bracket_tool_block(self):
        tool = {"name": "weather", "parameters": {"type": "object", "required": ["city"],
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}
        body = '[TOOL_CALL]\n{tool => "weather", args => {\n  --city "上海"\n}}\n[/TOOL_CALL]'

        def parse(text, tools, *, reason="stop", thinking=False, width=1):
            parser = server.parser_for_template(minimax_dialect.OPEN)(
                thinking=thinking, tools=tools, declared_only=True, stream_tools=True)
            events = [ev for i in range(0, len(text), width) for ev in parser.feed(text[i:i+width])]
            events.extend(parser.finish(reason))
            return [ev.call for ev in events if ev.kind == "tool_call"], "".join(
                ev.text for ev in events if ev.kind == "content")

        for width in (1, 7, 1024):
            for thinking in (False, True):
                calls, content = parse(("notes</think>\n" if thinking else "") + body, [tool],
                                       thinking=thinking, width=width)
                self.assertEqual([(c.name, c.arguments) for c in calls], [("weather", {"city": "上海"})])
                self.assertFalse(content.strip())
        both = body.replace('"上海"', '"上海" --days 2')
        self.assertEqual(parse(both, [tool])[0][0].arguments, {"city": "上海", "days": 2})
        for text in (body.replace("weather", "shell"), body.replace("--city", "--other"),
                     body.replace('"上海"', '4'), body.replace('"上海"', '"A" --city "B"'),
                     body.replace('"上海"', '"A" --days null'), body[:-1], body + " and then",
                     "The note said " + body, "```\n" + body + "\n```"):
            self.assertEqual(parse(text, [tool]), ([], text))
        self.assertEqual(parse(body, []), ([], body))
        self.assertEqual(parse(body, [tool], reason="length"), ([], body))

    def test_sampling_extensions(self):
        params = {"logit_bias": {"12": -100}, "logprobs": True, "top_logprobs": 3,
                  "allowed_token_ids": [4, 5], "seed": 0}
        self.assertEqual(m2.sampling_keys(params), " seed=0 logprobs=3 allowed=4,5 logit_bias=12:-100")
        self.assertEqual(m2.sampling_keys({"seed": 0, "strata_tune": {"pcie_frac": .4, "prefill_pipe": 192},
                                           "strata_checkpoint": False}), " seed=0 pcie_frac=0.4 pipe=192.0 ckpt=0")
        self.assertEqual(m2.sampling_keys({"seed": 0, "strata_tune": {"pcie_frac": True, "prefill_pipe": -1}}),
                         " seed=0")
        for value, suffix in ((True, " aux_cpus=1"), (0, " aux_cpus=0"), (2, ""), ("1", "")):
            self.assertEqual(m2.sampling_keys({"seed": 0, "strata_tune": {"aux_cpus": value}}), " seed=0" + suffix)
        m2.refuse(SimpleNamespace(minimax_m2_engine=True, info={"logit_bias": 1}), params)

    def test_request_effort_sets_a_budget_without_changing_the_m2_template(self):
        from serve import frontend
        tok = server.ByteTokenizer()
        tok.special_tokens = []
        engine = SimpleNamespace(minimax_m2_engine=True, batch=0, max_context=65536)
        tpl = frontend.ChatTemplate(None, source="{# <minimax:tool_call> #}{{ messages[0].content }}]~b]ai\n<think>{{ '\\n' }}")
        svc = server.Service(engine, tok, tpl)
        self.addCleanup(frontend.use_family, frontend._FAMILY)
        svc.set_family(m2.ARCH)
        svc.config_effort = "high"

        def prepare(**opts):
            req = svc.with_shared(dict(messages=[dict(role="user", content="test")], **opts), "openai")
            ids, thinking, _ = svc.prepare(*frontend.openai_to_messages(req), max_new=32000, req=req)
            return ids, thinking, svc.reasoning_budget(req)

        ids, on, budget = prepare()
        self.assertTrue(on)
        self.assertEqual(budget, 8192)
        for level, limit in (("minimal", 1024), ("low", 2048), ("medium", 4096), ("high", 8192),
                             ("xhigh", 16384), ("max", 16384)):
            self.assertEqual(prepare(reasoning_effort=level), (ids, True, limit))
        self.assertEqual(prepare(reasoning={"effort": "low"}), (ids, True, 2048))
        self.assertEqual(prepare(chat_template_kwargs={"reasoning_effort": "medium"}), (ids, True, 4096))
        off_ids, on, limit = prepare(reasoning_effort="none")
        self.assertFalse(on)
        self.assertIsNone(limit)
        self.assertNotEqual(ids, off_ids)
        self.assertEqual(prepare(reasoning_effort="low", reasoning_budget_tokens=37), (ids, True, 37))
        self.assertEqual(prepare(reasoning_effort="low", thinking_budget=0), (ids, True, None))
        with self.assertRaises(ValueError):
            prepare(reasoning_effort="unknown")

    def test_prompt(self):
        prefix = "]~b]ai\n<think>\n"
        svc = SimpleNamespace(hy4=False, minimax_m2=True, template=SimpleNamespace(render=lambda *a, **kw: prefix))
        for on in (True, False):
            self.assertEqual(server.Service.render_prompt(svc, [], None, {"enable_thinking": on}),
                             prefix if on else prefix + "</think>\n\n")

    def test_windows_binary(self):
        self.assertTrue(m2.is_engine("strata-minimax-m2.exe", []))
        self.assertTrue(m2.is_engine("STRATA-MINIMAX-M2.EXE", []))
        self.assertFalse(m2.is_engine("other.exe", []))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            name = "strata-minimax-m2.exe"
            release = root / "Release" / name
            release.parent.mkdir()
            release.touch()
            self.assertEqual(launcher.default_engine(root, name), release)
            (root / name).touch()
            self.assertEqual(launcher.default_engine(root, name), root / name)

    def test_wire(self):
        with tempfile.TemporaryDirectory() as folder:
            stub = Path(folder) / "stub.py"
            stub.write_text("""import sys
assert sys.argv[1:4] == ["--serve", "--model", "test.m2rp"]
print('READY 8192 stop', flush=True)
for line in sys.stdin:
    if line.startswith('QUIT'): break
    if not line.startswith('GEN '): continue
    if line.strip() != 'GEN 2 temperature=0 top_k=120 penalty_repeat=1.12 seed=0 4,5,6':
        print('ERR wrong GEN line ' + line, flush=True)
        continue
    print('RESUME 2')
    print('PP 3 3 5 200')
    print('T 11')
    print('T 200020')
    print('DONE 2 3 5 10 stop 0 0 2 370 496 126 0 0 1 0 chunk=1024 experts_streamed=7', flush=True)
""", encoding="utf-8")
            # Run the real pipes and process lifecycle on both platforms.
            popen = server.popen
            def launch(what, argv, **kwargs):
                self.assertEqual(Path(argv[0]).name, m2.EXE)
                return popen(what, [sys.executable, str(stub), *argv[1:]], **kwargs)
            with patch.object(server, "popen", side_effect=launch):
                e = server.StrataEngine(str(Path(folder) / m2.EXE), ["--model", "test.m2rp", "--prefill-batch", "1024"])
            try:
                self.assertTrue(e.minimax_m2_engine)
                self.assertEqual(e.model_path, "test.m2rp")
                for bad in ({"tools": [1]}, {"logprobs": True}, {"logit_bias": {"3": 1}}):
                    with self.assertRaises(ValueError):
                        m2.refuse(e, bad)
                sampling = dict(temperature=0, top_k=120, repetition_penalty=1.12, seed=0)
                out = list(e.generate([4, 5, 6], 2, sampling, threading.Event()))
                self.assertEqual([v for v in out if v is not None], [11, 200020])
                self.assertEqual((e.last["reused"], e.last["hits"], e.last["lookups"]), (2, 370, 496))
                self.assertEqual(e.last["experts_streamed"], 7)
            finally:
                e.close()


if __name__ == "__main__":
    unittest.main()
