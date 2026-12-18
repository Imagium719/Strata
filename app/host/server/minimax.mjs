/** MiniMax M2.7 source builds use --context, --prefill-batch and --parallel.
 * Keep the installer's executable, tokenizer, expert order and model paths.
 * The UI supplies typed settings, never an executable or a command line. */
export const MINIMAX_FAMILY = 'minimax-m2';
export const isMiniMax = config => config?.arch === MINIMAX_FAMILY;

function number(value, label, min, max) {
  if (!/^\d+$/.test(String(value)) || Number(value) < min || Number(value) > max) {
    throw new Error(label + ' must be between ' + min + ' and ' + max + '.');
  }
  return Number(value);
}

export function miniMaxOptions(input) {
  if (!input || typeof input !== 'object' || Array.isArray(input)) throw new Error('Choose MiniMax settings.');
  const gpu = String(input.cards ?? '').split(',').map(s => number(s.trim(), 'GPU index', 0, 255));
  if (gpu.length > 6 || new Set(gpu).size !== gpu.length) throw new Error('Choose one to six distinct NVIDIA cards.');
  const context = number(input.context, 'Context', 1024, 65536);
  const parallel = number(input.parallel ?? 1, 'Parallel requests', 1, 8);
  const kv = input.kv ?? 'int8';
  if (!['int8', 'fp16', 'q4_0', 'k8v4'].includes(kv)) throw new Error('Choose a MiniMax KV format.');
  const host = input.hostMiB === '' || input.hostMiB == null ? '' : String(number(input.hostMiB, 'Expert RAM in MiB', 0, 1048576));
  const resident = input.kvTokens === '' || input.kvTokens == null ? '' : String(number(input.kvTokens, 'Resident KV tokens', 1, context));
  return {cards: gpu.join(','), context, kv, parallel, hostMiB: host, kvTokens: resident, cpu: input.cpu === true,
    thinking: input.thinking !== false, lookup: input.lookup === true};
}

export function miniMaxConfig(config, input) {
  if (!isMiniMax(config) || !Array.isArray(config.args)) throw new Error('Choose an installed MiniMax M2.7 model.');
  const old = config.args, saved = config.ui_minimax;
  const opts = input || saved ? miniMaxOptions(input ?? saved) : null;
  let cfg = {...config, host: '127.0.0.1', open_browser: false, gpu_order: 'as_given'};
  if (opts) {
    const pairs = new Set(['--context', '--kv', '--kv-resident', '--parallel', '--host-expert-mib', '--file-prefetch',
      '--prefill-pipe', '--cpu-experts', '--pool-workers', '--pcie-frac', '--cpu-expert-pct',
      '--suffix-draft', '--lookup-max-t']);
    if (!opts.cpu) {
      for (const key of ['--pool-affinity', '--pool-cores', '--pool-tasks', '--host-core', '--aux-cpus',
        '--cpu-expert-kib', '--cpu-prefill']) pairs.add(key);
    }
    const args = [];
    for (let i = 0; i < old.length; i++) {
      if (pairs.has(old[i])) { i++; continue; }
      if (!opts.cpu && old[i] === '--no-host-worker') continue;
      if (old[i] !== '--kv8') args.push(old[i]);
    }
    const gpu = opts.cards.split(',').map(Number);
    args.push('--context', String(opts.context));
    if (opts.kv === 'int8') args.push('--kv8');
    else args.push('--kv', opts.kv === 'fp16' ? 'f16' : opts.kv);
    if (opts.parallel > 1) args.push('--parallel', String(opts.parallel));
    if (opts.kvTokens) args.push('--kv-resident', opts.kvTokens);
    if (opts.hostMiB) args.push('--host-expert-mib', opts.hostMiB, '--file-prefetch', '12');
    if (opts.cpu) args.push('--cpu-experts', 'auto', '--pcie-frac', 'auto');
    if (opts.lookup) args.push('--suffix-draft', '4');
    if (gpu.length > 1) args.push('--prefill-pipe', 'auto');
    cfg = {...cfg, args, gpu, ui_minimax: opts, reasoning_effort: opts.thinking ? 'high' : 'none'};
    delete cfg.gpu_roles;
  }
  return {cfg, resources: null, visionPreferences: {}, parallelChoice: {explicit: true}, parallelNote: null};
}
