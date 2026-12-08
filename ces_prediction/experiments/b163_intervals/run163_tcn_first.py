"""Execute the registered TCN-only subset without editing the frozen runner."""
import hashlib
import json
from pathlib import Path

from run163_a1 import repaired_source


def tcn_source(source):
    source = repaired_source(source)
    replacements = (
        ("    rtc=read(args.adapter/'checks.json');rtr=read(args.adapter/'report.json')\n", ""),
        ("    assert rtc['all_pass'] and rtc['report_sha256']==sha(args.adapter/'report.json') and rtr['prediction_sha256']==sha(args.adapter/'predictions.npz')\n", ""),
        ("    point_tcn=d['point'];point_rt=np.full(len(point_tcn),np.nan)", "    point_tcn=d['point'];assert len(pos)==np.isfinite(d['truth']).sum()"),
        ("    with np.load(args.adapter/'predictions.npz',allow_pickle=False) as z:point_rt[pos]=z['RT_BES']\n", ""),
        (" and np.isfinite(point_rt[finite]).all()", " and np.isfinite(point_tcn[finite]).all()"),
        ("adapter_report_sha256=sha(args.adapter/'report.json')", "base_report_sha256=sha(args.base/'report.json')"),
        ("[('TCN_BES',point_tcn),('RT_BES',point_rt)]", "[('TCN_BES',point_tcn)]"),
        ("len(weights)==12", "len(weights)==6"),
        ("all_twelve_before_evaluation", "all_six_before_evaluation"),
        ("point_tcn if name=='TCN_BES' else point_rt", "point_tcn"),
        ("    pairs.extend([('TCN_BES__'+method,'RT_BES__'+method) for method in ('constant','conditional','neighbour_scale',*ARMS)])\n", ""),
        ("'pack','adapter','base','grid','out'", "'pack','base','grid','out'"),
        ("set_per_process_memory_fraction(.5)", "set_per_process_memory_fraction(.2)"),
        ("radius=np.full(len(cells),quantile95(np.abs(residual[cal])));records={}", "global_radius=quantile95(np.abs(residual[cal]));radius=np.full(len(cells),global_radius);records={}"),
        ("else float(radius[0])", "else global_radius"),
        ("batch='B163',scope='Exploratory conditional calibrated intervals; identical fit/cal/evaluation groups for two frozen point estimators'", "batch='B163_A2',scope='Exploratory conditional calibrated intervals; frozen BES-only TCN'"),
        (",'RT_BES is a scalar literature adaptation, not original RTCAKENN.'", ""),
    )
    for old, new in replacements:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    marker = "    np.savez_compressed(args.out/'intervals.npz',**stored)"
    paired_cells = """    for left,right in pairs:
        pair=contrasts[left+'_vs_'+right]
        pair['cells']={}
        for cell in range(6):
            selected=cells[test]==cell
            cell_group=group[test][selected]
            if selected.sum()<100 or len(np.unique(cell_group))<5:
                continue
            _,cell_inv,cell_n,cell_w=bootstrap(cell_group)
            values={}
            for metric,factor in [('coverage',100),('width',1)]:
                difference=factor*(raw[left][metric][selected]-raw[right][metric][selected])
                item=mean_interval(difference,cell_inv,cell_n,cell_w)
                lo,hi=item['ci95']
                item['excludes_zero']=bool(lo>0 or hi<0)
                values[metric]=item
            pair['cells'][str(cell)]=values
"""
    assert source.count(marker) == 1
    return source.replace(marker, paired_cells + marker)


if __name__ == "__main__":
    original = Path(__file__).with_name("run163.py")
    root = original.parents[3]
    manifest = json.loads((root / "local_revalidation_manifest.json").read_text())
    for relative, expected in manifest["sha256"].items():
        assert hashlib.sha256((root / relative).read_bytes()).hexdigest() == expected, relative
    namespace = {"__file__": str(original), "__name__": "__main__"}
    exec(compile(tcn_source(original.read_text(encoding="utf8")), str(original), "exec"), namespace)
