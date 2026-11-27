"""Profile initialization and repeated joint multilinear assembly separately."""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from _paths import DATA_DIR, CACHE_DIR, RESULTS_DIR

import cProfile,copy,json,pstats,sys,time
from pathlib import Path
folder=RESULTS_DIR
sys.path.insert(0,str(Path(__file__).resolve().parents[3] / 'src'))
import VeraGridEngine.api as vge
from threadpoolctl import threadpool_limits


def summarize(profile):
    stats=pstats.Stats(profile)
    items=[]
    for (path,line,name),(primitive,total,self_time,cumulative,callers) in stats.stats.items():
        items.append(dict(function=name,file=path,line=line,calls=total,self_s=self_time,cumulative_s=cumulative))
    return sorted(items,key=lambda item:item['cumulative_s'],reverse=True)[:40]


def main():
    grid=vge.open_file(str(DATA_DIR/'controlled_fixture.veragrid'))
    for device in grid.get_injection_devices_iter():
        for block in device.rms_model.get_all_blocks():
            for var in block.state_vars+block.algebraic_vars+block.diff_vars:var.name=f'v_{var.uid}'
    pf=vge.power_flow(grid,vge.PowerFlowOptions(tolerance=1e-8))
    options=vge.RmsOptions(problem_type=vge.RmsProblemTypes.Multilinear,tolerance=1e-8,max_iter=50)
    with threadpool_limits(limits=1,user_api='blas'):
        problem=vge.RmsProblemMultilinear(grid=copy.deepcopy(grid),options=options,pf_results=pf)
        problem.get_small_signal_matrices(problem.get_x0(),problem.get_dx0())
        initialization=cProfile.Profile()
        for repeat in range(5):
            owned=copy.deepcopy(grid)
            initialization.enable();problem=vge.RmsProblemMultilinear(grid=owned,options=options,pf_results=pf);initialization.disable()
        x,dx=problem.get_x0(),problem.get_dx0()
        matrices=cProfile.Profile()
        for repeat in range(10):
            matrices.enable();problem.get_small_signal_matrices(x,dx);matrices.disable()
        initialization.dump_stats(str(folder/'multilinear_initialization.prof'))
        matrices.dump_stats(str(folder/'multilinear_matrices.prof'))
        result=dict(initialization_repetitions=5,matrix_repetitions=10,initialization=summarize(initialization),matrices=summarize(matrices))
        (folder/'multilinear_phase_profile.json').write_text(json.dumps(result,indent=2))
        for label in ('initialization','matrices'):
            print(label)
            for item in result[label][:18]:print(item['function'],item['calls'],round(item['self_s'],4),round(item['cumulative_s'],4),item['file'].split('/')[-1])


if __name__=='__main__':main()
