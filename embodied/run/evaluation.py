"""Fresh-environment evaluation shared by training and checkpoint evaluation."""
import contextlib
import hashlib
import json
import time

PROTOCOL = 'freshenv_rng0_v2'


def summarize(records):
  seeds = [int(r['eval_map_seed']) for r in records]
  if len(seeds) != len(set(seeds)):
    raise ValueError('Duplicate evaluation map seeds')
  result = {'evaluation_protocol': PROTOCOL, 'episodes': len(records),
            'unique_maps': len(set(seeds)), 'policy_seed_counter_start': 0}
  result['map_seed_list_sha256'] = hashlib.sha256(
      json.dumps(sorted(seeds)).encode()).hexdigest()
  workers = {int(r['worker']) for r in records}
  slots = {int(r['eval_map_slot']) for r in records}
  for worker in workers:
    actual = [int(r['eval_map_slot']) for r in records if r['worker'] == worker]
    if actual != list(range(len(slots))):
      raise ValueError(f'Invalid map order or coverage for worker {worker}: {actual}')
  for name, subset in [('all', records),
                       ('original', [r for r in records if r['eval_map_slot'] < 4]),
                       ('added', [r for r in records if r['eval_map_slot'] >= 4])]:
    if not subset:
      continue
    for metric in ('success', 'collision', 'crash', 'timeout'):
      count = sum(float(r[metric]) for r in subset)
      prefix = '' if name == 'all' else name + '_'
      result[prefix + metric] = count / len(subset)
      result[prefix + metric + '_count'] = int(count)
  return result


def evaluate(agent, factories, quota, parallel=True, callbacks=(), diagnostics=None):
  import embodied
  started = time.monotonic()
  diagnostic_path = None
  if diagnostics and diagnostics.get('mode', 'off') != 'off':
    from functools import partial
    from pathlib import Path
    from .diagnostics import recording_factory, write_json
    mode = diagnostics['mode']
    if mode not in ('summary', 'full'):
      raise ValueError(f'Unknown diagnostic mode: {mode}')
    diagnostic_path = Path(diagnostics['directory']).resolve()
    diagnostic_path.mkdir(parents=True, exist_ok=False)
    metadata = dict(diagnostics.get('metadata', {}), schema_version=1,
                    mode=mode, evaluation_protocol=PROTOCOL, status='running',
                    workers=len(factories), episodes_per_worker=quota)
    checkpoint = metadata.get('checkpoint')
    if checkpoint:
      checkpoint_file = Path(checkpoint)
      if checkpoint_file.is_dir():
        checkpoint_file = checkpoint_file / 'agent.pkl'
      if checkpoint_file.is_file():
        digest = hashlib.sha256()
        with checkpoint_file.open('rb') as handle:
          for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
        metadata['checkpoint_sha256'] = digest.hexdigest()
    write_json(diagnostic_path / 'run.json', metadata)
    factories = [partial(recording_factory, f, str(diagnostic_path), mode, quota, i)
                 for i, f in enumerate(factories)]
  records, indices, starts, lengths = [], {}, {}, {}
  counter = 0
  driver = embodied.Driver(factories, parallel=parallel)

  def record(tran, worker):
    if tran['is_first']:
      starts[worker], lengths[worker] = counter - 1, 0
    lengths[worker] += 1
    if not tran['is_last']:
      return
    index = indices.get(worker, 0)
    row = {'worker': worker, 'episode_index_in_cycle': index,
           'policy_rng_counter_at_episode_start': starts[worker],
           'episode_length': lengths[worker] - 1}
    for key, value in tran.items():
      if key.startswith('log/') and getattr(value, 'ndim', None) == 0:
        row[key.split('/')[-1]] = float(value)
    if int(row['eval_map_slot']) != index:
      raise ValueError(f'Evaluation map order mismatch: {row}')
    indices[worker] = index + 1
    records.append(row)

  def policy(*args):
    nonlocal counter
    counter += 1
    return agent.policy(*args, mode='eval')

  driver.on_step(record)
  for callback in callbacks:
    driver.on_step(callback)
  try:
    context = agent.evaluation() if hasattr(agent, 'evaluation') else contextlib.nullcontext()
    with context:
      if diagnostic_path and diagnostics.get('save_snapshot', False):
        import elements
        snapshot = diagnostic_path / 'agent.ckpt'
        elements.checkpoint.save(str(snapshot), {'agent': agent.save})
        metadata['checkpoint'] = str(snapshot)
        write_json(diagnostic_path / 'run.json', metadata)
      driver.reset(agent.init_policy)
      driver(policy, episodes_per_env=quota)
  finally:
    driver.close()
  if len(records) != len(factories) * quota or any(
      indices.get(i, 0) != quota for i in range(len(factories))):
    raise ValueError('Incomplete evaluation map coverage')
  summary = summarize(records)
  summary['duration_seconds'] = time.monotonic() - started
  if diagnostic_path:
    files = list(diagnostic_path.glob('*.episode.json'))
    if len(files) != len(records):
      raise RuntimeError('Diagnostic episode coverage mismatch')
    write_json(diagnostic_path / 'run.json', dict(metadata, status='complete',
                                                 episodes=len(records)))
    summary['diagnostics_directory'] = str(diagnostic_path)
  return records, summary
