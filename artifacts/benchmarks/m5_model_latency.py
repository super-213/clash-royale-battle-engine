import json
import sys
import time
from pathlib import Path

ROOT = Path('/Users/jiangzhihao/workspace/clash-royale-battle-engine')
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from gymnasium import spaces
from native_engine.native_vec_env import native_observation_space
from native_engine.native_recurrent_model import NativeRoleAwareActionConditionedWorldModelRecurrentPolicy
from native_engine.planning_policy import NativePlanningAgent

torch.manual_seed(20261028)
rng = np.random.default_rng(20261028)

def observation(schema):
    space = native_observation_space(schema)
    obs = {key: rng.uniform(.05, .95, size=(1, *value.shape)).astype(np.float32)
           for key, value in space.spaces.items()}
    obs['hand'] = np.array([[1, 2, 3, 4, 5]], dtype=np.int32)
    obs['entity_mask'][:] = 1
    obs['action_history'][:, :, 0] = 1
    obs['action_mask'][:] = 1
    obs['scalar'][:, :2] = 1
    return space, obs

results = dict(chip='Apple M5 Pro', memory_gib=48, torch=torch.__version__, batch_size=1,
               weights='random initialization, default architecture; not trained checkpoint',
               input='synthetic full-size observation, all 128 entity slots valid',
               timing='warm predict wall-clock including CPU/MPS transfer and MPS synchronization; excludes capture/actuation',
               results=[])

def measure(label, call, device, count):
    def sync():
        if device == 'mps':
            torch.mps.synchronize()
    first = time.perf_counter()
    call(); sync()
    first_ms = (time.perf_counter() - first) * 1000
    for _ in range(5):
        call(); sync()
    samples = []
    for _ in range(count):
        sync(); begin = time.perf_counter()
        call(); sync()
        samples.append((time.perf_counter() - begin) * 1000)
    row = dict(label=label, device=device, samples=count, first_call_ms=first_ms,
               median_ms=float(np.median(samples)), p95_ms=float(np.percentile(samples, 95)),
               max_ms=float(max(samples)))
    results['results'].append(row)
    print(json.dumps(row), flush=True)

for device in ('mps', 'cpu'):
    space, obs = observation('native_model_v4')
    policy = NativeRoleAwareActionConditionedWorldModelRecurrentPolicy(
        space, spaces.MultiDiscrete([5,32,18]), lambda _: .0003,
        features_extractor_kwargs=dict(cross_dim=64, attention_heads=4, entity_layers=2, spatial_channels=64),
        world_model_hidden_dim=128).to(device)
    policy.set_training_mode(False)
    state = [None]
    def ppo_call():
        action, state[0] = policy.predict(obs, state=state[0], episode_start=np.array([False]), deterministic=True)
        return action
    params = sum(p.numel() for p in policy.parameters())
    aux = sum(p.numel() for p in policy.world_model.parameters())
    print(json.dumps(dict(model='ppo', device=device, parameters=params, auxiliary_parameters=aux)), flush=True)
    results['ppo_parameters'] = params
    results['ppo_auxiliary_parameters'] = aux
    measure('default_ppo', ppo_call, device, 100)
    del policy

    _, obs = observation('native_model_v3')
    agent = NativePlanningAgent(device=device, seed=20261028)
    params = sum(p.numel() for p in agent.policy.parameters())
    results['planning_parameters'] = params
    print(json.dumps(dict(model='planning', device=device, parameters=params)), flush=True)
    for budget in (0, 8, 16, 32, 64):
        agent.search_settings.budget = budget
        state = [None]
        def planning_call():
            action, state[0] = agent.predict(obs, state=state[0], episode_start=np.array([False]), deterministic=True)
            return action
        measure(f'planning_budget_{budget}', planning_call, device, 50 if budget == 0 else 20)
        results['results'][-1]['actual_search'] = {
            k: agent.last_search[0][k] for k in ('transitions', 'depth')}
    del agent
    if device == 'mps':
        torch.mps.empty_cache()

destination = ROOT / 'artifacts/benchmarks/m5_pro_single_battle_latency_20261028.json'
destination.write_text(json.dumps(results, indent=2) + '\n')
print(str(destination), flush=True)
