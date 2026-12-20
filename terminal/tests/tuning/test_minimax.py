"""The MiniMax shape has a different command line and no draft confidence setting."""
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from strata_control import arg_layers, autotune, presets, tune_apply, tune_engine, tune_knobs, tune_session, tuning


def profile(*args):
    return {"arch": "minimax-m2", "backend": "cuda", "exe": "strata-minimax-m2", "gpu": [4, 2],
            "gpu_order": "as_given", "model_name": "minimax-test",
            "args": ["--model", "test.m2rp", "--context", "8192", "--kv8", "--prefill-batch", "1024",
                     "--balance-layers", "--adaptive", *args]}


class MiniMaxTuning(unittest.TestCase):
    def context(self, *args):
        return autotune.context_from_config(
            profile(*args), engine_backend="cuda", opts=autotune.Options(allow_placement=True),
            system={"gpus": [{"index": i, "vram_total_mib": 22000} for i in range(6)]})

    def test_class_and_candidates(self):
        ctx = self.context("--cpu-experts", "8")
        self.assertEqual(autotune.detect_family(ctx.base_args), "minimax-m2")
        self.assertEqual((ctx.family, ctx.gpu_count, ctx.context_tokens), ("minimax-m2", 2, 8192))
        planned, _ = tune_knobs.plan_arms(ctx)
        self.assertEqual({p.arm.id for p in planned}, {"m2_graph", "m2_pipe", "m2_adapt", "m2_cpu_prefill"})
        ctx.facts = tune_session.parse_facts("MiniMax schedule prefill_stages=1 pool_workers=0 "
                                             "pcie_frac=1 cold_bytes=0 adaptive=1 batch_slots=0")
        planned, _ = tune_knobs.plan_arms(ctx)
        self.assertEqual([p.arm.id for p in planned], ["m2_graph"])
        ctx = self.context("--tier", "A", "--prefill-pipe", "auto", "--decode-graph")
        self.assertFalse(tune_knobs.plan_arms(ctx)[0])
        ctx = self.context("--tier", "B")
        planned, _ = tune_knobs.plan_arms(ctx)
        self.assertIn("m2_cpu_misses", [p.arm.id for p in planned])
        ctx.allow_placement = False
        self.assertEqual([p.arm.id for p in tune_knobs.plan_arms(ctx)[0]], ["m2_graph"])

    def test_thorough_workers_follow_the_live_pool(self):
        for workers in (2, 6, 23):
            ctx = self.context("--cpu-experts", "auto")
            ctx.facts = {"workers": workers, "cold_bytes": 1000}
            planned, _ = tune_knobs.plan_arms(ctx, mode="thorough")
            candidates = [p.args for p in planned if p.arm.id == "m2_workers_minus1"]
            if workers == 2:
                self.assertFalse(candidates)
                continue
            self.assertEqual(candidates, [{"--pool-workers": workers - 1}])
            argv = tune_knobs.apply_to_argv(ctx.base_args, candidates[0])
            self.assertNotIn("--cpu-experts", argv)
            self.assertEqual(argv[argv.index("--pool-workers") + 1], str(workers - 1))

    def test_per_request_gates(self):
        ctx = self.context("--cpu-experts", "8")
        tuner = autotune.Tuner(SimpleNamespace(system=lambda: {}), ctx.base_args, {}, ctx,
                               autotune.Options(allow_placement=True), total_ram_mib=32768)
        keys = set()

        def decode(tune, count):
            keys.update(tune or {})
            return 30

        e = SimpleNamespace(facts={"cold_bytes": 1024, "workers": 8}, decode_once=decode)
        self.assertTrue(tuner._per_request_stage(e))
        self.assertEqual(keys, {"pcie_frac", "aux_cpus"})
        ctx.engine_flags = ["--pcie-frac"]
        keys.clear()
        self.assertTrue(tuner._per_request_stage(e))
        self.assertEqual(keys, {"pcie_frac"})
        e.facts["workers"] = 0
        self.assertFalse(tuner._per_request_stage(e))
        e.facts.update(workers=8, cold_bytes=0)
        self.assertFalse(tuner._per_request_stage(e))

    def test_cpu_scope(self):
        cfg = profile("--cpu-experts", "auto")
        machine = presets.tune_machine
        with patch.object(machine, "hardware_identity", side_effect=lambda **kw: {"hard": {"logical": 64}}):
            with patch.object(machine.os, "sched_getaffinity", return_value=set(range(16)), create=True):
                first = presets.current_identity(cfg)
            with patch.object(machine.os, "sched_getaffinity", return_value=set(range(64)), create=True):
                whole = presets.current_identity(cfg)
                custom = presets.current_identity({**cfg, "env": {"STRATA_POOL_CORES": "1-4"}})
        for original in (first, custom):
            verdict = presets.staleness({"identity": original}, whole)
            self.assertEqual(verdict["state"], "hard")
            self.assertTrue(any("CPU cores" in text for text in verdict["reasons"]))

    def test_calibration_record_scope(self):
        cfg = profile("--cpu-experts", "auto")
        with patch.object(presets.tune_machine.os, "sched_getaffinity", return_value={1, 2}, create=True) as mask:
            rec = arg_layers.calibration_record({"--pcie-frac": "0.20"}, cfg)
            self.assertEqual(rec["max_context"], "8192")
            self.assertTrue(arg_layers._calibration_fits(rec, cfg))
            self.assertFalse(arg_layers._calibration_fits(rec, {**cfg, "gpu": [2, 4]}))
            longer = {**cfg, "args": ["16384" if a == "8192" else a for a in cfg["args"]]}
            self.assertFalse(arg_layers._calibration_fits(rec, longer))
            mask.return_value = {3, 4}
            self.assertFalse(arg_layers._calibration_fits(rec, cfg))

    def test_slot_and_identity(self):
        cfg = profile("--parallel", "2")
        c = presets.choices_from_config(cfg)
        self.assertEqual((c["family"], c["context"], c["kv"]), ("minimax-m2", 8192, "int8"))
        self.assertEqual(presets.start_requests(cfg), 2)
        for gpu in ([4, 2, 3, 5], [2, 4]):
            other = presets.choices_from_config({**cfg, "gpu": gpu})
            self.assertNotEqual(presets.slot_key(c, "same"), presets.slot_key(other, "same"))
        with tempfile.TemporaryDirectory() as root, patch.object(presets.tune_machine, "hardware_identity", return_value={}):
            model = Path(root) / "sample.m2rp"
            exe = Path(root) / "strata-minimax-m2"
            exe.write_bytes(b"test engine")
            model.write_bytes(b"model")
            cfg["args"][1] = str(model)
            ident = presets.current_identity(cfg, exe=str(exe))
            self.assertTrue(ident["model"]["sha256_shard1"])
            self.assertTrue(ident["engine"]["sha256"])
            self.assertEqual(ident["engine"]["backend"], "cuda")

    def test_dimension_subset_and_aliases(self):
        with patch.object(presets.tune_machine, "cpu", return_value={"physical": 8}):
            self.assertEqual(presets.tune_machine.minimax_worker_choices(), ("auto", 7, 5, 4, 2))
        flags = ["--kv", "--pcie-frac", "--pool-workers", "--host-core", "--pool-affinity"]
        with patch.object(tuning, "engine_flag_inventory", return_value=flags):
            for tier, suffix in (("A", ""), ("B", ""), ("A", ".exe"), ("B", ".exe")):
                p = tuning.plan_tuning(Path("strata-minimax-m2" + suffix), "cuda", "m2", "generation",
                                       {"minimax_tier": tier})
                dims = {d["id"]: d["values"] for d in p.dimensions}
                if tier == "A":
                    self.assertEqual(set(dims), {"kv"})
                else:
                    self.assertIn("auto", dims["pool_workers"])
                    self.assertNotIn(0, dims["pool_workers"])
        cfg = profile("--cpu-experts", "4", "--cpu-expert-pct", "70")
        changed = tune_apply.apply_args_to_config(cfg, ["--pool-workers", "8", "--kv", "int8", "--pcie-frac", "0"])
        self.assertTrue({"--kv8", "--cpu-experts", "--cpu-expert-pct"}.isdisjoint(changed["args"]))
        self.assertEqual(changed["args"][:2], ["--model", "test.m2rp"])
        self.assertIn("--kv8", cfg["args"])
        for flags in (["--pcie-frac", "0.5"], ["--pool-affinity", "auto"], ["--host-core", "2"]):
            changed = tune_apply.apply_args_to_config(profile(), flags)
            self.assertEqual(changed["args"][changed["args"].index("--pool-workers") + 1], "auto")

    def test_real_protocol_with_stub_and_fresh_profile(self):
        with tempfile.TemporaryDirectory() as temp:
            exe = Path(temp) / "engine.py"
            exe.write_text("""import sys
assert sys.argv[1:4] == ['--serve', '--model', 'test.m2rp']
assert '--cpu-experts' not in sys.argv and '--pool-workers' in sys.argv
assert '--expert-profile-save' not in sys.argv
print('READY 8192 stop', flush=True)
line = input()
assert line.startswith('GEN 3 ')
print('PP 8 8 25 320')
print('T 1')
print('T 2')
print('T 3')
print('DONE 3 8 25 100 length 0 0', flush=True)
""", encoding="utf-8")
            cfg = profile("--cpu-experts", "3", "--expert-profile-save", str(Path(temp) / "private"))
            cfg.update(exe=str(exe))
            measure = tune_engine.minimax_measure(exe, cfg, {"prompt_tokens": 8, "max_new": 3}, 15, 15)
            metrics = measure(SimpleNamespace(args={"--pool-workers": "8"}))
            self.assertEqual(metrics["tokens_per_s"], 20)
            self.assertEqual(metrics["prefill_tokens_per_s"], 320)
            self.assertEqual(metrics["ttft_ms"], 25)
