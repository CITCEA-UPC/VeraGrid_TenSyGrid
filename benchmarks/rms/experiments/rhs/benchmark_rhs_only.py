import sys,time,copy,json
from pathlib import Path
root=Path(__file__).resolve().parents[4];sys.path.insert(0,str(root/'benchmarks/rms'));sys.path.insert(0,str(root/'benchmarks/rms/primary_benchmarks'))
from _paths import RESULTS_DIR
from benchmark_controlled_pipeline import prepare,vge
from controlled_matched_probe import SeededDae,adapt_native
from VeraGridEngine.Simulations.Rms.problems.rms_problem_phasor import RmsProblemPhasor
from VeraGridEngine.Devices.Events.rms_events_group import RmsEventsGroup
from threadpoolctl import threadpool_limits
import numpy as np
with threadpool_limits(limits=1):
 grid,pf,_,_=prepare();problems={}
 for name,cls,kind in [('dae',SeededDae,vge.RmsProblemTypes.PowerBalance),('phasor',RmsProblemPhasor,vge.RmsProblemTypes.Multilinear),('ml',vge.RmsProblemMultilinear,vge.RmsProblemTypes.Multilinear)]:
  g=copy.deepcopy(grid)
  if name=='dae':adapt_native(g)
  p=cls(grid=g,options=vge.RmsOptions(problem_type=kind),pf_results=pf)
  if name=='dae':p.set_events_group(RmsEventsGroup('rhs benchmark'))
  x=p.get_x0();dx=p.get_dx0()
  # Distinct candidate points force genuine equation evaluation, not result-cache hits.
  points=[x.copy() for _ in range(32)]
  for k,point in enumerate(points): point[0]+=(k+1)*1e-7
  for point in points:p.evaluate_rhs(point,dx)
  problems[name]=(p,points,dx)
 report={'description':'RHS-only, fixed parameters, warmed, 32 varying x candidates; no Jacobian/integration/parameter rebuilds','runs_us':{n:[] for n in problems},'calls_per_run':3200}
 for repeat in range(7):
  for name in (list(problems) if repeat%2==0 else list(reversed(problems))):
   p,points,dx=problems[name];start=time.perf_counter()
   for k in range(3200):p.evaluate_rhs(points[k%32],dx)
   elapsed=(time.perf_counter()-start)/3200*1e6
   report['runs_us'][name].append(elapsed)
 report['median_us']={n:float(np.median(v)) for n,v in report['runs_us'].items()}
 (RESULTS_DIR/'rhs_only_results.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
