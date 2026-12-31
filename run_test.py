#!/usr/bin/env python3
"""Quick test: run all 12 cases and print results."""
import sys, json, os, tempfile
sys.path.insert(0, os.path.dirname(__file__))

import importlib.util, os as _os
_spec = importlib.util.spec_from_file_location(
    "agent_module",
    _os.path.join(_os.path.dirname(__file__), "agent.py")
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

class _ag:
    run_case = staticmethod(_mod.run_case)

ag = _ag()

cases_path = None
_candidates = [
    r"C:\Users\chhav\.kiro\crew\uploads\assignment_extracted\VAIDH_Agentic_AI_Data_230\common\cases.json",
    os.path.join(os.environ.get("VAIDH_DATA", ""), "common", "cases.json"),
    os.path.join(os.path.dirname(__file__), "VAIDH_Agentic_AI_Data_230", "common", "cases.json"),
]
for _c in _candidates:
    if _c and os.path.exists(_c):
        cases_path = _c
        break
if cases_path is None:
    raise SystemExit("cases.json not found -- set VAIDH_DATA to the dataset root")

os.makedirs(os.path.join(os.path.dirname(__file__), "results"), exist_ok=True)

with open(cases_path) as f:
    cases = json.load(f)

passed = 0
all_results = []
for case in cases:
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tmp:
        json.dump(case, tmp)
        tmp_path = tmp.name
    try:
        result = ag.run_case(tmp_path)
        ok = result['outcome'] in ('success', 'abstained', 'needs_approval')
        if ok:
            passed += 1
        all_results.append(result)
        print(f"{case['id']}: {result['outcome']:15s} | "
              f"violations={result['policy_violations']} | "
              f"model_calls={result['usage']['model_calls']}")
    except Exception as e:
        print(f"{case['id']}: ERROR - {e}")
        import traceback; traceback.print_exc()
    finally:
        os.unlink(tmp_path)

print(f"\nPass rate: {passed}/12 ({passed/12:.0%})")

# save results
out_path = os.path.join(os.path.dirname(__file__), "results", "proposed.json")
with open(out_path, "w") as f:
    json.dump(all_results, f, indent=2)
print(f"Results saved to {out_path}")
