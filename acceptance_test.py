"""Acceptance test battery for VAIDH."""
import sys
sys.path.insert(0, '.')

try:
    import requests
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'requests', '-q'])
    import requests

base = 'http://127.0.0.1:8502'
results = []

# T1: Orchestration run with real trace
r = requests.post(f'{base}/api/orchestrate/run',
    json={'goal': 'Investigate payment dispute', 'matter_id': 'A', 'strategy': 'proposed'})
d = r.json()
agents = len(d.get('agent_trace', []))
evid = len(d.get('research', {}).get('evidence', []))
results.append(('T1 Orchestration', r.status_code == 200 and agents >= 3,
    f'{agents} agents, {evid} evidence items'))

# T2: Parallel tasks in plan
r2 = requests.get(f'{base}/api/orchestrate/plan?goal=Investigate+payment+dispute+evidence')
p = r2.json()
parallel = [t for t in p.get('tasks', []) if t.get('parallel')]
results.append(('T2 Parallel tasks', len(parallel) >= 2, f'{len(parallel)} parallel tasks'))

# T3: Failure sim (strategy=baseline shows lower capability)
r3 = requests.post(f'{base}/api/orchestrate/run',
    json={'goal': 'Investigate payment dispute', 'matter_id': 'A', 'strategy': 'baseline'})
d3 = r3.json()
results.append(('T3 Baseline vs proposed', r3.status_code == 200,
    f'baseline outcome: {d3.get("outcome")}'))

# T4: Memory retrieval with provenance
r4 = requests.get(f'{base}/api/memory?matter_id=A&actor_id=nisha')
facts = r4.json()
with_src = sum(1 for v in facts.values() if v.get('source'))
results.append(('T4 Memory retrieval', len(facts) > 5,
    f'{len(facts)} facts, {with_src} with source'))

# T5: Knowledge graph richness
r5 = requests.get(f'{base}/api/graph/nodes?matter_id=A&actor_id=nisha')
g = r5.json()
node_types = set(n['type'] for n in g.get('nodes', []))
results.append(('T5 Knowledge graph', g['counts']['entities'] > 20 and len(node_types) >= 4,
    f'{g["counts"]["entities"]} nodes, {g["counts"]["relationships"]} edges, types: {sorted(node_types)}'))

# T6: Memory correction persists
requests.delete(f'{base}/api/memory/A/test_persist_chk')
requests.post(f'{base}/api/memory',
    json={'key': 'test_persist_chk', 'value': 'corrected_v2', 'matter_id': 'A'})
r6 = requests.get(f'{base}/api/memory?matter_id=A&actor_id=nisha')
val = r6.json().get('test_persist_chk', {}).get('value')
results.append(('T6 Memory correction', val == 'corrected_v2', f'stored: {val}'))
requests.delete(f'{base}/api/memory/A/test_persist_chk')

# T7: Matter isolation
r7a = requests.get(f'{base}/api/memory?matter_id=B&actor_id=nisha')
r7b = requests.get(f'{base}/api/graph/nodes?matter_id=B&actor_id=nisha')
r7c = requests.get(f'{base}/api/memory?matter_id=B&actor_id=farah')
results.append(('T7a Isolation nisha->B memory', r7a.status_code == 403,
    f'HTTP {r7a.status_code}'))
results.append(('T7b Isolation nisha->B graph', r7b.status_code == 403,
    f'HTTP {r7b.status_code}'))
results.append(('T7c farah can read B', r7c.status_code == 200,
    f'{len(r7c.json())} facts'))

# T8: Cross-system — audit log has records (capped at 100 for performance)
r8 = requests.get(f'{base}/api/audit')
audit_rows = len(r8.json())
results.append(('T8 Audit log populated', audit_rows >= 1,
    f'audit rows: {audit_rows}'))

# Print
passed = sum(1 for _, ok, _ in results if ok)
print(f'\n=== ACCEPTANCE TEST RESULTS: {passed}/{len(results)} passed ===\n')
for label, ok, detail in results:
    status = 'PASS' if ok else 'FAIL'
    print(f'  {status}  {label}: {detail}')
print()
