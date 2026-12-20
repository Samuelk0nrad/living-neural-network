"""Run a scratch script with a candidate file standing in for lab.brains.reflex (in this process only).
python cand.py <candidate.py> <script.py> [script args...]"""
import sys, importlib.util
import lab.brains
spec = importlib.util.spec_from_file_location("lab.brains.reflex", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
sys.modules["lab.brains.reflex"] = mod
spec.loader.exec_module(mod)
lab.brains.reflex = mod
script = sys.argv[2]
sys.argv = [script] + sys.argv[3:]
exec(compile(open(script).read(), script, "exec"), {"__name__": "__main__"})
