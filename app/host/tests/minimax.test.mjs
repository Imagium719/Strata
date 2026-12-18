import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { miniMaxConfig, miniMaxOptions } from '../server/minimax.mjs';
import { isNativeStrata, nativeStrataVisionShard } from '../server/native-strata.mjs';

const base = {arch: 'minimax-m2', exe: '/src/engine', gpu: [0, 1],
  args: ['--model', '/local/rp.m2rp', '--cache-order', '/local/hot.order', '--kv8', '--context', '8192',
    '--adaptive', '--prefill-batch', '1024', '--decode-graph']};

test('the desktop load keeps the local paths and the selected card order', () => {
  const {cfg} = miniMaxConfig(base, {cards: '4, 2', context: 4096, kv: 'k8v4', cpu: true,
    parallel: 2, hostMiB: '0', kvTokens: '1024', thinking: false, lookup: true, exe: '/bad'});
  assert.equal(cfg.exe, base.exe);
  assert.equal(cfg.host, '127.0.0.1');
  assert.equal(cfg.gpu_order, 'as_given');
  assert.deepEqual(cfg.gpu, [4, 2]);
  assert.deepEqual(cfg.args.slice(0, 4), base.args.slice(0, 4));
  assert.equal(cfg.reasoning_effort, 'none');
  assert.equal(isNativeStrata(cfg), true);
  assert.equal(nativeStrataVisionShard(cfg), null);
  for (const [key, value] of [['--parallel','2'], ['--host-expert-mib','0'], ['--kv-resident','1024'],
      ['--kv','k8v4'], ['--cpu-experts','auto'], ['--suffix-draft','4'], ['--context','4096']]) {
    assert.equal(cfg.args.filter(f => f === key).length, 1);
    assert.equal(cfg.args[cfg.args.indexOf(key) + 1], value);
  }
  assert(!cfg.args.includes('--batch'));
  assert(!cfg.args.includes('--kv8'));
  assert.deepEqual(miniMaxConfig(cfg).cfg, cfg);
  const {cfg: reset} = miniMaxConfig(cfg, {cards: '0', context: 8192});
  assert.deepEqual(reset.args.filter(x => x.startsWith('--')).sort(), base.args.filter(x => x.startsWith('--')).sort());
});

test('the desktop rejects invalid MiniMax memory and GPU selections', () => {
  for (const change of [{cards:'1,1'}, {cards:'1,,2'}, {cards:'2,3,4,5,6,7,8'}, {cards:'-1'},
      {hostMiB: '-4'}, {kvTokens: '8193'}, {kv: 'fp8'}, {context: 1}, {parallel: 9}]) {
    assert.throws(() => miniMaxOptions({cards:'1,2', context:8192, ...change}));
  }
});

test('a registered MiniMax bundle is its own text-only group even without the public catalog', async () => {
  const out = await build({entryPoints:['src/lib/custom-models.ts'], write:false, bundle:true, format:'esm'});
  const {withCustomBuilds, CUSTOM_FILE_TYPES} = await import('data:text/javascript;base64,' + Buffer.from(out.outputFiles[0].text).toString('base64'));
  const row = {custom:true, model:'minimax-m2-aabbcc', base_family:'minimax-m2', base_model:'m2.7',
    display_name:'My local model', custom_bytes: 64 * 1024**3};
  const [group] = withCustomBuilds([], [row]);
  assert.equal(group.title, 'MiniMax M2.7');
  assert.equal(group.sizes[0].id, row.model);
  assert.equal(group.sizes[0].images, false);
  assert.deepEqual(CUSTOM_FILE_TYPES[group.family], ['m2rp', 'gguf']);
});

test('a GGUF keeps its own embedded tokenizer and no calibration order', () => {
  const shard = '/local/q4-00001-of-00004.gguf';
  const config = {...base, tokenizer: shard, args: ['--model', shard, ...base.args.slice(4)]};
  const {cfg} = miniMaxConfig(config, {cards: '2,3,1,0', context: 8192, hostMiB: 8192});
  assert.deepEqual(cfg.args.slice(0, 2), ['--model', shard]);
  assert.equal(cfg.tokenizer, shard);
  assert.equal(isNativeStrata(cfg), true);
  assert.equal(nativeStrataVisionShard(cfg), null);
  assert(!cfg.args.includes('--cache-order'));
  assert(!cfg.args.includes('--rp-cache'));
});

test('the MiniMax CPU switch resets old calibration aliases and can disable the entire pool', () => {
  const saved = {...base, args: [...base.args, '--pool-workers', '15', '--cpu-prefill', '1',
    '--no-host-worker', '--host-core', 'last', '--cpu-expert-pct', '80']};
  const input = {cards: '2,3', context: 8192};
  const off = miniMaxConfig(saved, input).cfg.args;
  for (const flag of ['--pool-workers', '--cpu-prefill', '--no-host-worker', '--host-core', '--cpu-expert-pct']) {
    assert.ok(!off.includes(flag));
  }
  const on = miniMaxConfig(saved, {...input, cpu: true}).cfg.args;
  assert.ok(!on.includes('--pool-workers') && !on.includes('--cpu-expert-pct'));
  assert.equal(on[on.indexOf('--cpu-experts') + 1], 'auto');
});
