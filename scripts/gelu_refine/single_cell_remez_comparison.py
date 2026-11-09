"""Hermite and degree 3..10 Remez corrections on one arbitrary-width cell.

No width-one assumptions: t=(x-a)/(b-a), endpoint slopes scale by h,
x derivatives of the polynomial scale by h**(-order), and the integral
of the polynomial scales by h. Maximum and mean are continuous metrics.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import shutil

import mpmath as mp
import degree_error_table as independent
import polynomial_gelu as pg
from add_degree_mean_error import primitive_gelu


def hermite(a,b):
    h=b-a
    ya,yb=independent.gelu(a),independent.gelu(b)
    ma,mb=h*independent.f_derivative(a,1),h*independent.f_derivative(b,1)
    return [ya,ma,-3*ya+3*yb-2*ma-mb,2*ya-2*yb+ma+mb]


def poly(c,t,order=0):
    d=[c[k]*mp.factorial(k)/mp.factorial(k-order) for k in range(order,len(c))]
    return mp.polyval(list(reversed(d)),t) if d else mp.mpf(0)


def extrema(a,b,c,audit=False,endpoint_hermite=False):
    degree=len(c)-1;h=b-a
    roots=independent.top_roots(degree+1) if audit else pg.derivative_roots(degree+1)
    critical=[x for x in roots if a<x<b]
    counts={}
    for k in range(degree,0,-1):
        if audit:
            target=lambda x: independent.f_derivative(x,k)
        else:
            target=lambda x: pg.q(x,k)+(1 if k==1 else 0)
        def error(x):
            if endpoint_hermite and k==1 and x in (a,b):
                return mp.mpf(0)
            return target(x)-poly(c,(x-a)/h,k)/h**k
        cuts=[a]+critical+[b]
        new=[x for x in critical if error(x)==0]
        for lo,hi in zip(cuts,cuts[1:]):
            if error(lo)*error(hi)<0:
                new.append(independent.bisect(error,lo,hi))
        critical=sorted(set(new));counts[str(k)]=len(critical)
    return [a]+critical+[b],counts


def choose_alternation(points,error,count):
    runs=[]
    for x in sorted(set(points)):
        value=error(x)
        if value==0:continue
        if runs and mp.sign(value)==mp.sign(runs[-1][1]):
            if abs(value)>abs(runs[-1][1]):runs[-1]=(x,value)
        else:runs.append((x,value))
    assert len(runs)>=count,(len(runs),count)
    imax=max(range(len(runs)),key=lambda i:abs(runs[i][1]))
    options=[runs[i:i+count] for i in range(len(runs)-count+1) if i<=imax<i+count]
    return max(options,key=lambda r:min(abs(y) for x,y in r))


def fit(task):
    left,right,degree=task
    mp.mp.dps=110
    a,b=mp.mpf(left),mp.mpf(right);h=b-a
    base=hermite(a,b);count=degree+2
    residual=lambda t:independent.gelu(a+h*t)-poly(base,t)
    ref=[(1-mp.cos(mp.pi*i/(count-1)))/2 for i in range(count)]
    history=[]
    for iteration in range(100):
        weights=[1/mp.fprod(ref[i]-ref[j] for j in range(count) if j!=i) for i in range(count)]
        values=[residual(t) for t in ref]
        level=mp.fsum(w*v for w,v in zip(weights,values))/mp.fsum(w*(-1)**i for i,w in enumerate(weights))
        leveled=[v-level*(-1)**i for i,v in enumerate(values)]
        correction=list(mp.lu_solve(mp.matrix([[t**k for k in range(degree+1)] for t in ref[:-1]]),mp.matrix(leveled[:-1])))
        merged=[v+(base[k] if k<4 else 0) for k,v in enumerate(correction)]
        points,_=extrema(a,b,merged)
        error=lambda x:independent.gelu(x)-poly(merged,(x-a)/h)
        upper=max(abs(error(x)) for x in points)
        selected=choose_alternation(points+[a+h*t for t in ref],error,count)
        lower=min(abs(y) for x,y in selected);gap=(upper-lower)/upper
        history.append(dict(iteration=iteration+1,upper=mp.nstr(upper,80),lower=mp.nstr(lower,80),relative_gap=mp.nstr(gap,50)))
        if gap<mp.mpf('1e-35'):
            return dict(degree=degree,hermite=independent.strings(base),correction=independent.strings(correction),
                        merged=independent.strings(merged),history=history,
                        maximum_at_fit_precision=mp.nstr(upper,80))
        ref=[(x-a)/h for x,y in selected]
    raise RuntimeError(f'Degree {degree} did not converge')


def audit(task):
    left,right,row,is_baseline=task
    mp.mp.dps=140
    a,b=mp.mpf(left),mp.mpf(right);h=b-a
    c=list(map(mp.mpf,row['merged']));degree=len(c)-1
    if is_baseline:
        # This baseline is exact endpoint Hermite, not the rounded archival
        # polynomial. Rebuild at audit precision and enforce its exact endpoint
        # identities; decimal storage rounding otherwise creates artificial
        # lobes about 1e-55 wide whose areas are below subtraction precision.
        exact=hermite(a,b)
        assert max(abs(x-y) for x,y in zip(c,exact))<mp.mpf('1e-100')
        c=exact
    points,counts=extrema(a,b,c,audit=True,endpoint_hermite=is_baseline)
    def error(x):
        if is_baseline and x in (a,b):
            return mp.mpf(0)
        return independent.gelu(x)-poly(c,(x-a)/h)
    errors=[error(x) for x in points];maximum=max(map(abs,errors))
    additional={}
    if not is_baseline:
        assert abs(maximum/mp.mpf(row['maximum_at_fit_precision'])-1)<mp.mpf('1e-65')
        selected=choose_alternation(points,error,degree+2)
        lower=min(abs(y) for x,y in selected)
        gap=(maximum-lower)/maximum
        assert gap<mp.mpf('1e-35')
        base=list(map(mp.mpf,row['hermite']));corr=list(map(mp.mpf,row['correction']))
        assert max(abs(c[k]-corr[k]-(base[k] if k<4 else 0)) for k in range(degree+1))<mp.mpf('1e-100')
        additional=dict(lower_bound=mp.nstr(lower,80),relative_alternation_gap=mp.nstr(gap,50))
    else:
        for x in [a,b]:
            assert abs(error(x))<mp.mpf('1e-100')
            assert abs(independent.f_derivative(x,1)-poly(c,(x-a)/h,1)/h)<mp.mpf('1e-100')
    def root_error(x):
        return mp.mpf(0) if is_baseline and x in (a,b) else error(x)
    roots=[x for x in points[1:-1] if root_error(x)==0]
    for lo,hi in zip(points,points[1:]):
        if root_error(lo)*root_error(hi)<0:roots.append(independent.bisect(root_error,lo,hi))
    cuts=[a]+sorted(set(roots))+[b]
    primitive=lambda x:primitive_gelu(x)-h*mp.fsum(c[k]*((x-a)/h)**(k+1)/(k+1) for k in range(len(c)))
    parts=[]
    for lo,hi in zip(cuts,cuts[1:]):
        area=primitive(hi)-primitive(lo)
        assert area!=0
        assert all(mp.sign(error(lo+(hi-lo)*j/8))==mp.sign(area) for j in range(1,8))
        with mp.workdps(90):
            numeric=mp.quad(error,[lo,(lo+hi)/2,hi],method='gauss-legendre',maxdegree=8)
            relative=abs(numeric-area)/abs(area)
        assert relative<mp.mpf('1e-50'),relative
        parts.append(dict(left=mp.nstr(lo,85),right=mp.nstr(hi,85),signed_area=mp.nstr(area,85),
                          numeric_integral=mp.nstr(numeric,85),relative_difference=mp.nstr(relative,40)))
    mae=mp.fsum(abs(mp.mpf(p['signed_area'])) for p in parts)/h
    assert 0<mae<=maximum
    grid_max=max(abs(error(a+h*k/2000)) for k in range(2001))
    assert grid_max<=maximum*(1+mp.mpf('1e-90'))
    # Check the analytic derivative formula against direct differentiation of erf GELU.
    for x in [a+h/7,a+h*3/7,a+h*6/7]:
        for k in range(1,degree+2):
            assert abs(mp.diff(independent.gelu,x,k)-independent.f_derivative(x,k))<mp.mpf('1e-100')
    return dict(method='Hermite only' if is_baseline else f'Hermite + Remez degree {degree}',
                baseline=is_baseline,degree=degree,left=left,right=right,width=str(h),
                baseline_definition='exact endpoint values and slopes at audit precision' if is_baseline else None,
                maximum_absolute_error=mp.nstr(maximum,80),mean_absolute_error=mp.nstr(mae,80),
                extrema=[dict(x=mp.nstr(x,85),error=mp.nstr(y,85)) for x,y in zip(points,errors)],
                zero_locations=[mp.nstr(x,85) for x in sorted(set(roots))],
                signed_pieces=parts,derivative_root_counts=counts,grid_points=2001,
                grid_maximum=mp.nstr(grid_max,80),all_passed=True,**additional)


def sci(value):
    m,e=f'{float(value):.6e}'.split('e')
    return '$'+m+r'\times10^{'+str(int(e))+'}$'


def main(out,left,right,workers):
    assert right>left
    out.mkdir(parents=True,exist_ok=False)
    (out/'source').mkdir();(out/'fits').mkdir();(out/'checks').mkdir()
    for name in ['single_cell_remez_comparison.py','degree_error_table.py','polynomial_gelu.py','remez_cubic.py','add_degree_mean_error.py']:
        shutil.copy2(Path(__file__).parent/name,out/'source'/name)
    independent.save(out/'plan.json',dict(scope=[left,right],cell_count=1,interval=right-left,
                                         coordinate='t=(x-left)/(right-left)',target='exact erf GELU',
                                         correction_degrees=list(range(3,11)),endpoint_constraints_on_correction=False,
                                         fit_precision=110,audit_precision=140,quadrature_precision=90,
                                         relative_remez_gap_target='1e-35',precision_agreement='1e-65',
                                         numerical_integral_agreement='1e-50',
                                         mean_definition='integral(abs(error), left, right)/(right-left)',
                                         data_dependency=False,model_inference=False,fixed_point=False,
                                         source_hashes={p.name:independent.sha(p) for p in (out/'source').glob('*.py')}))
    (out/'plan.sha256').write_text(independent.sha(out/'plan.json')+'\n')
    fitted=[]
    with mp.workdps(110):
        baseline=dict(degree=3,merged=independent.strings(hermite(mp.mpf(left),mp.mpf(right))))
    independent.save(out/'hermite.json',baseline)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(fit,(left,right,d)) for d in range(3,11)]
        for future in as_completed(futures):
            result=future.result();fitted.append(result)
            independent.save(out/'fits'/f'degree{result["degree"]:02}.json',result)
            print(f'Degree {result["degree"]} fit converged in {len(result["history"])} exchanges.',flush=True)
    fitted.sort(key=lambda r:r['degree'])
    independent.save(out/'coefficients.json',dict(baseline=baseline,compensated=fitted))
    independent.save(out/'coefficient_freeze.json',dict(coefficients_sha256=independent.sha(out/'coefficients.json'),
                                                      plan_sha256=independent.sha(out/'plan.json')))
    tasks=[(left,right,baseline,True)]+[(left,right,r,False) for r in fitted]
    results=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(audit,t) for t in tasks]
        for future in as_completed(futures):
            result=future.result();results.append(result)
            name='hermite' if result['baseline'] else f'degree{result["degree"]:02}'
            independent.save(out/'checks'/f'{name}.json',result)
            print(f'{name}: maximum and mean verified.',flush=True)
    results.sort(key=lambda r:(not r['baseline'],r['degree']))
    with mp.workdps(140):
        for previous,current in zip(results,results[1:]):
            assert mp.mpf(current['maximum_absolute_error'])<mp.mpf(previous['maximum_absolute_error'])
        for row in results:
            row['maximum_reduction_factor']=mp.nstr(mp.mpf(results[0]['maximum_absolute_error'])/mp.mpf(row['maximum_absolute_error']),40)
            row['mean_reduction_factor']=mp.nstr(mp.mpf(results[0]['mean_absolute_error'])/mp.mpf(row['mean_absolute_error']),40)
    independent.save(out/'results.json',results)
    lines=['# 單格 Hermite 與 Remez 誤差比較','',
           f'整個 [{left},{right}] 視為一格，interval={right-left}。原Hermite為三次，使用兩端的精確GELU值及導數。', '',
           '所有補償都對這個單格重新求解，無端點值或斜率限制；Hermite加d次補償，合併後最高仍為d次。', '',
           '| 方法 | 最大絕對誤差 | 平均絕對誤差 |','|---|---:|---:|']
    for r in results:
        name='Hermite only' if r['baseline'] else f'Hermite + {r["degree"]} 次 Remez'
        lines.append('| '+name+' | '+sci(r['maximum_absolute_error'])+' | '+sci(r['mean_absolute_error'])+' |')
    lines += ['',
              f'最大誤差為整個區間內 max |精確erf GELU − 近似值|；平均誤差為絕對誤差積分除以區間長度{right-left}，正負不抵消。', '',
              '格內座標為 t=(x-left)/(right-left)。Hermite斜率項乘格寬，對x求k階導數時多項式除以格寬的k次方，積分時乘格寬。沒有套用舊版長度1的公式。', '',
              '110位擬合後凍結係數，140位直接erf及不同導數公式、精確有理數根隔離逐階找全部極值；Remez相對上下界差小於 $10^{-35}$，兩種精度最大值相對差小於 $10^{-65}$。', '',
              '平均誤差在全部變號位置切段，140位解析積分逐段與90位數值積分核對，相對差小於 $10^{-50}$。另查每組2001點，以及直接微分erf的導數公式。', '',
              '本表是理想實數曲線的高精度數值驗證，非區間算術嚴格證明；未使用dataset、模型推論、係數量化、定點運算或zkp效能測試。Remez以最大誤差為目標，平均誤差是同一組係數的量測值。', '',
              '本次為獨立單格曲線比較，不更動正式模型雙總覽。全部係數及驗證資料保存於coefficients.json、fits/與checks/。', '']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    independent.save(out/'validation.json',dict(all_passed=True,cases=9,interval=right-left,cell_count=1,
                                               maximum_and_mean_verified=True,width_scaling_checked=True,
                                               direct_derivative_checks=True,rigorous_interval_certificate=False))
    frozen=json.loads((out/'coefficient_freeze.json').read_text())
    assert independent.sha(out/'coefficients.json')==frozen['coefficients_sha256']
    independent.save(out/'artifact_hashes.json',{str(p.relative_to(out)):independent.sha(p) for p in out.rglob('*') if p.is_file()})
    print(out/'RESULTS.md',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--left',type=int,default=-4)
    parser.add_argument('--right',type=int,default=2)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    main(args.output.resolve(),args.left,args.right,args.workers)
