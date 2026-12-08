"""Import the matched sensor-history ablation only after both audits pass."""
from pathlib import Path

HERE=Path(__file__).resolve().parent


def tokens(table):
    report=HERE/'evidence/b156_current_tcn.json';checks=HERE/'evidence/b156_checks.json'
    if not report.exists() and not checks.exists():
        return dict(CURRENT_TCN_RESULTS='The additional matched current-sensor TCN comparison is pending. No error difference is inferred from its registration.',
                    CURRENT_TCN_RESULTS_KO='추가한 동일 구조 현재 센서 TCN 대조는 완료 전이다. 등록 사실로 오차 차이를 추론하지 않는다.')
    assert report.is_file() and checks.is_file(),'Incomplete B156 evidence import'
    import build_results as B
    r,_=B.audited('b156_current_tcn','b156_checks');base,bmeta=B.audited('b155_validation','b155_checks')
    assert r['rows']==base['rows'] and r['clusters']==base['clusters']
    assert r['protocol']==base['protocol'] and r['selection']==base['selection']
    assert r['support_sha256']==base['support_sha256']
    assert r['sources']['dependency_report_sha256']==bmeta['audited_sha256']
    names={'TCN':'Sensor-history TCN','TCN_current':'Current-sensor TCN','Snapshot':'Snapshot MLP'}
    rows=[]
    for key in ('TCN','TCN_current'):
        m=r['metrics'][key];lo,hi=m['RMSE_ci95']
        rows.append([names[key],f"{m['RMSE_eV']:.1f} [{lo:.1f}, {hi:.1f}]",f"{m['MAE_eV']:.1f}",f"{m['bias_eV']:+.1f}"])
    metrics=table(['Estimator','RMSE (eV)','MAE (eV)','Bias (eV)'],rows)
    effects=[]
    for key in ('TCN_vs_TCN_current','TCN_current_vs_Snapshot'):
        v=r['contrasts'][key];lo,hi=v['ci95'];assert v['excludes_zero']==bool(lo>0 or hi<0)
        digits=2
        while any(0<abs(x)<.5*10**(-digits) for x in (lo,hi)):digits+=1
        value=f"{v['MSE_change_percent']:+.{digits}f}% [{lo:+.{digits}f}, {hi:+.{digits}f}]; "+('yes' if v['excludes_zero'] else 'no')
        effects.append([' / '.join(names[k] for k in key.split('_vs_')),value])
    comparisons=table(['Candidate / reference','MSE change (%)'],effects)
    return dict(CURRENT_TCN_RESULTS='**Table 5.** Matched TCN accuracy on the same chronological rows.\n\n'+metrics+'\n\n**Table 6.** Paired sensor-history and neural-control contrasts.\n\n'+comparisons,
        CURRENT_TCN_RESULTS_KO='**표 5.** 같은 시간순 채점 행의 동일 구조 TCN 정확도.\n\n'+metrics+'\n\n**표 6.** 대응 센서 이력·신경망 대조.\n\n'+comparisons)
