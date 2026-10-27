"""Full row comparisons keep LSE proxy discrepancy distinct from kernel tests."""
import csv,math,time
from occupancy import save

def compare_saved(output,baseline,method02,summary,config):
    """Read saved references once, retaining original indices and unknown rows."""
    started=time.perf_counter()
    comparisons={name:{'compared_states':0,'finite_distance_states':0,'environment_max_abs_error_m':0.,'self_max_abs_error_m':0.,
        'environment_sum_abs':0.,'environment_sum_squared':0.,'label_mismatches':0,'false_safe':0,'false_unsafe':0,'unknown':0,'environment_rows_over_error_budget':0,
        'signed_underestimate_min_m':None,'signed_underestimate_max_m':None,'signed_underestimate_violations':0}
        for name in ['method01b','method02']}
    target=0;previous=-1;errors=[]
    with (output/'results.csv').open(newline='') as actual_stream,(baseline/'results.csv').open(newline='') as fcl,(method02/'results.csv').open(newline='') as esdf,(output/'label_mismatches.csv').open('w',newline='') as stream,(output/'distance_discrepancies.csv').open('w',newline='') as error_stream:
        actual=csv.DictReader(actual_stream);row=next(actual,None)
        error_writer=csv.DictWriter(error_stream,fieldnames=['baseline_state_index','reference','environment_abs_error_m','reference_environment_m','lse_proxy_environment_m']);error_writer.writeheader()
        writer=csv.writer(stream);writer.writerow(['baseline_state_index','reference','reference_safe','lse_proxy_safe','reference_environment_m','lse_proxy_environment_m'])
        for a,b in zip(csv.DictReader(fcl),csv.DictReader(esdf),strict=True):
            if row is None:break
            index=int(a['state_index'])
            if index!=int(b['baseline_state_index']):raise ValueError('Saved reference order changed')
            if index!=int(row['baseline_state_index']):continue
            if index<=previous:raise ValueError('Query state indices must be increasing')
            previous=index
            if int(row['state_index'])!=target:raise ValueError('LSE result row order changed')
            for name,reference in [('method01b',a),('method02',b)]:
                result=comparisons[name];result['compared_states']+=1
                if int(row['unknown']):result['unknown']+=1;continue
                de,ds=float(row['environment_proxy_m']),float(row['self_distance_m'])
                re,rs=float(reference['environment_distance_m']),float(reference['self_distance_m'])
                if not all(math.isfinite(v) for v in [de,ds,re,rs]):raise ValueError('Nonfinite accepted distance')
                if int(row['safe'])!=int(de>=config['environment_margin_m'] and ds>=config['self_margin_m']):raise ValueError('Incorrect safety label')
                e,s=abs(de-re),abs(ds-rs);result['finite_distance_states']+=1
                signed=re-de;tol=config['environment_error_roundoff_m']
                result['signed_underestimate_min_m']=signed if result['signed_underestimate_min_m'] is None else min(result['signed_underestimate_min_m'],signed)
                result['signed_underestimate_max_m']=signed if result['signed_underestimate_max_m'] is None else max(result['signed_underestimate_max_m'],signed)
                result['signed_underestimate_violations']+=signed < config['environment_underestimate_min_m']-tol or signed > config['environment_underestimate_max_m']+tol
                result['environment_max_abs_error_m']=max(result['environment_max_abs_error_m'],e)
                result['self_max_abs_error_m']=max(result['self_max_abs_error_m'],s)
                result['environment_sum_abs']+=e;result['environment_sum_squared']+=e*e
                budget=config['validation_max_environment_abs_error_m'] if name=='method01b' else 2e-7
                result['environment_rows_over_error_budget']+=e>budget
                if e>budget:
                    error={'baseline_state_index':index,'reference':name,'environment_abs_error_m':e,'reference_environment_m':re,'lse_proxy_environment_m':de}
                    error_writer.writerow(error)
                    if len(errors)<100:errors.append(error)
                old,new=int(reference['safe']),int(row['safe'])
                if old!=new:
                    result['label_mismatches']+=1;result['false_safe']+=new==1;result['false_unsafe']+=new==0
                    writer.writerow([index,name,old,new,re,de])
            target+=1;row=next(actual,None)
    if row is not None or target!=summary['states']:raise ValueError('Missing reference state rows')
    for name,result in comparisons.items():
        n=result['finite_distance_states'];budget=config['validation_max_environment_abs_error_m'] if name=='method01b' else 2e-7
        self_budget=config['validation_max_self_abs_error_m'] if name=='method01b' else 2e-7
        result['environment_mean_abs_error_m']=result.pop('environment_sum_abs')/n if n else None
        result['environment_rmse_m']=math.sqrt(result.pop('environment_sum_squared')/n) if n else None
        result.update(environment_euclidean_error_used_for_acceptance=name=='method01b',environment_error_budget_m=budget,self_error_budget_m=self_budget,thresholds_relaxed=False,
            distance_error_acceptance_passed=result['unknown']==0 and result['signed_underestimate_violations']==0,
            reference_environment_margin_m=config['reference_environment_margin_m'],lse_environment_margin_m=config['environment_margin_m'],label_comparison_uses_different_margins=True,
            all_rows_within_error_budget=result['unknown']==0 and result['environment_max_abs_error_m']<=budget and result['self_max_abs_error_m']<=self_budget)
        save(output/f'comparison_to_{name}.json',result)
    save(output/'distance_discrepancies.json',{'first_100_cases':errors,'all_cases_csv':'distance_discrepancies.csv','scope':'Differences from saved references; not proof of which side is correct'})
    return comparisons,time.perf_counter()-started

