"""Refresh the selected comparison from the signed rerun, preserving its predecessor."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPORT = ROOT/'reports/five_methods_distance_query_comparison_20261026.md'
ATTACH = ROOT/'reports/distance_query_comparison_20261026'


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def main():
    preparation = ROOT/'reports/method_05_bspline_signed_preparation_20261027'
    formal = ROOT/'reports/method_05_bspline_signed_formal_20261027'
    acceptance = ROOT/'reports/method_05_bspline_signed_acceptance_20261027'
    p, f, a = [load(path/'summary.json') for path in (preparation, formal, acceptance)]
    r, s = a['method'], a['method']['overall']
    d = load(acceptance/'remaining_state_diagnostics.json')
    assert f['states'] == s['states'] == 963979 and f['query_outputs_valid']
    assert s['environment_rows_over_budget'] == 7 and d['same_indices_as_methods_02_03']
    assert not r['distance_error_acceptance_passed']
    predecessor = HERE/'previous_comparison.md'
    if not predecessor.exists():
        shutil.copy2(REPORT, predecessor)
        for name in ('metrics.json','source_receipts.json','verification.json'):
            shutil.copy2(ATTACH/name,HERE/('previous_'+name))
    text = predecessor.read_text()
    def paragraph(prefix, replacement):
        nonlocal text
        lines = text.splitlines()
        found = [i for i,line in enumerate(lines) if line.startswith(prefix)]
        assert len(found) == 1, (prefix,len(found))
        lines[found[0]] = replacement
        text = '\n'.join(lines)+'\n'
    n3 = lambda value: f'{value:,.3f}'
    mm = lambda value: f'{value*1000:.6f}'
    count = lambda value: f'{value:,}'
    wall = f['query_wall_seconds']
    avg = wall/963979*1e6
    rss = f['peak_process_rss_bytes']/2**30
    fw = f['worker_seconds_sum']
    table_count = 0
    def table(match):
        nonlocal table_count
        lines = match.group(0).splitlines()
        rows = [[c.strip() for c in line.strip().strip('|').split('|')] for line in lines]
        header = rows[0]
        table_count += 1
        for row in rows[2:]:
            if row[0].startswith('法5'):
                if header[1] == '查询墙钟（s）':
                    row[:] = ['法5：球＋有符号距离B样条',n3(wall),f'{avg:.3f}',f'{rss:.3f}','重跑后仍有7个状态超过环境差预算']
                elif header[1] == '运动侧表示':
                    row[2] = 'FP64有符号距离B样条控制值'
                elif header[1] == '本次选定的离线工作':
                    row[1:3] = ['原凸块独立距离采样、内部符号及控制值封存',n3(p['runner_elapsed_seconds'])]
                elif header[1] == '初始化（s）':
                    row[1:] = [n3(f['initialization_seconds']),f"{f['warmup_seconds']:.6f}",n3(wall),n3(f['output_write_seconds'])]
                elif header[1].startswith('FK／几何更新'):
                    row[1:] = [n3(fw[k]) for k in ['fk_and_centers','environment_values_and_active_gradient','self_query_and_validity']]
                elif header[1] == '按本实现判安全':
                    row[1:] = [count(f['safe']),count(f['unsafe']),str(f['unknown']),'有符号距离B样条与自碰撞，12／1 mm']
        if header[0].startswith('相对法1B保存结果'):
            values = {
                '对照状态数':count(s['states']), '环境最大绝对差（mm）':mm(s['environment_max_abs_error_m']),
                '环境平均绝对差（mm）':mm(s['environment_mean_abs_error_m']), '环境均方根误差RMSE（mm）':mm(s['environment_rmse_m']),
                '环境超过2 mm预算的状态数':count(s['environment_rows_over_budget']),
                '自碰撞最大绝对差（µm）':f"{s['self_max_abs_error_m']*1e6:.6f}",
                '参考不安全、查询判安全':count(r['reference_unsafe_proxy_safe']),
                '参考安全、查询判不安全':count(r['reference_safe_proxy_unsafe']),
                '原配置标签差异合计':count(r['label_mismatches']),
                '统一12／1 mm门槛的标签差异':count(r['common_margin_label_mismatches'])}
            for row in rows[2:]:
                row[-1] = values[row[0]]
        if header[0] == '按FCL环境距离分层':
            for row,key in zip(rows[2:],['reference_penetrating','reference_nonpenetrating','reference_environment_within_2mm_of_12mm']):
                row[-1] = mm(r['strata'][key]['environment_max_abs_error_m'])
        return '\n'.join('| '+' | '.join(row)+' |' for row in rows)+'\n'
    text = re.sub(r'(?:^\|[^\n]*\n)+',table,text,flags=re.M)
    assert table_count == 9
    paragraph('更新日期：', '更新日期：2026-10-27。法5已改为有符号距离控制值，独立建场并重跑全量查询与FCL误差验收；旧无符号下界结果保留为历史版本。本文比较固定工台下五类方法、六个实现：法1为凸块FCL（1A）与球模型FCL（1B），法2为ESDF，法3为TSDF，法4为采样LSE，法5为有符号距离B样条。时间单位为秒，长度为毫米，内存为GiB。')
    paragraph('法5从相同压缩占据独立计算控制值', '法5独立从同288个原凸块计算半格控制点的有符号距离，不读取占据或法2/3/4的场值。控制间距2 mm，控制值FP64；正距离控制值截断于200 mm，负距离不截断，不减体素覆盖修正或统一平移量。每次三次均匀B样条求值仍使用64个控制值。环境代理间隙为全部1037球的最小“函数值减球半径”，再减12 mm得到屏障值。该场是距离近似，不是保守下界。')
    paragraph('法5正式运行记录完整求值', f"法5本轮正式运行完整求值{f['query_statistics']['evaluated_spheres']:,}球，平均{f['query_statistics']['evaluated_spheres']/963979:.3f}球/状态；其余候选由下界筛去。差分界已按新控制场重新扫描并封存，正式查询恢复同一场的界并预触达；筛选界只约束当前样条函数，不提供对FCL的误差保证或几何保守性。")
    paragraph('法4/5共用512', '法4使用512,588,262个占据体素的封存输入。历史原生mesh转占据63.028 s，含外层监督为63.715 s，二者嵌套不能相加；解析场构建11.278 s另列。法4的3929.563 s只覆盖后续网格采样与发布，其中采样3922.914 s。旧法5也曾复用该占据；本轮有符号距离B样条直接使用原凸块几何。')
    paragraph('法5本轮不重复体素化', f"法5本轮独立生成202,464,000个控制值，建场及封存{n3(p['runner_elapsed_seconds'])} s；其中无符号几何距离采样{n3(p['field']['unsigned_control_sampling_seconds'])} s，凸体内部符号处理{n3(p['field']['signed_interiors_seconds'])} s，均为建场子项。建场采用最多8个进程采样、串行符号处理，进程组RSS采样峰值{p['build_process']['peak_sampled_rss_bytes']/2**30:.3f} GiB。1664个确定性几何探针与逐凸体三角面/绕数参照核对通过，属于有限点软件检查。新场已全量检查有限性并校验哈希，未复用旧EDT距离。")
    paragraph('初始化范围包括场或几何加载', f"初始化包括场或几何加载、查询上下文和筛选准备。法3含共享米制解码0.689 s；法2/3/4的最近节点界准备计入各自初始化。法5使用新场的封存差分界，mmap预触达{f['bounds_prefault_seconds']:.6f} s包含在初始化{f['initialization_seconds']:.6f} s中；行缓冲分配与线程准备{f['dispatch_preparation_seconds']:.6f} s另列并排除于查询。完整场哈希校验也在查询前单列，未作为查询收益。")
    paragraph('在线查询使用一个原生进程', '在线查询使用一个原生进程、8个外层worker，BLAS/OpenMP等环境线程预算设为1；这不等于实测整个进程始终只有8个线程。法2/3离线距离采样最多8个进程，法4采样为8线程、4个区域计划构建槽位，法5新控制值采样最多8个进程、符号处理串行。离线并行组织不同。')
    paragraph('法4/5当前使用3 GiB', '法4/5使用3 GiB进程组RSS采样停止阈值，并非严格物理内存硬上限。法5建场启动前检查2 GiB主机可用内存余量，本轮建场与查询均未触发RSS阈值。法4正式查询超时24小时，法5为600 s，均未触发。不同批次没有统一的历史CPU亲和性、物理核／SMT映射、频率、后台负载和页缓存记录。')
    paragraph('法4/5补充验收前后均核对', '2026-10-26对旧法4/5全量CSV核对并复查143个FCL状态，其中8个穷举。2026-10-27对新法5另行核对全部963,979条CSV及源文件、场、运行库哈希，复查120个FCL状态，其中8个穷举及解析球—球复核。两轮新FCL距离均与保存值一致。它们支持参照的可重复性，未证明全部状态的FCL数值正确。')
    paragraph('门槛附近一行属于', f"门槛附近一行是非负距离子集，不与前两行相加。法4非负距离段有826,818个状态超预算。新法5负距离段最大差{mm(r['strata']['reference_penetrating']['environment_max_abs_error_m'])} mm、超预算0个；非负距离段超预算7个；12 mm门槛附近最大差{mm(r['strata']['reference_environment_within_2mm_of_12mm']['environment_max_abs_error_m'])} mm、超预算0个。旧版普遍偏低及内部常值问题已不再主导结果。")
    paragraph('本状态集中，法4/5原配置', f"法4在本状态集中未出现“FCL不安全、代理判安全”。新法5与FCL有{r['label_mismatches']}个标签差异：{r['reference_unsafe_proxy_safe']}个FCL不安全而法5判安全，{r['reference_safe_proxy_unsafe']}个反向差异。距离差预算通过与阈值标签一致是不同要求；本次保留原12／1 mm门槛，不能沿用旧法5的保守下界结论。")
    paragraph('原软件检查继续保留', '原软件检查作为历史记录保留。新法5增加有符号平面值/梯度与负距离筛选检查，82项原生检查及18项Python测试通过；同4096状态的筛选与全1037球穷举CSV逐字节一致，正式计时后另执行8状态适配复核。几何误差结论来自独立全量对照。')
    paragraph('法5约5.733 mm理论偏差', '旧法5的约5.733 mm理论范围针对截断占据并集无符号距离，含覆盖修正和统一下移；本轮有符号距离控制值已经改变该函数定义，旧界不再适用。新场没有统一保守性承诺，2 mm控制间距仍须与实际距离误差分别报告。')
    text = text.replace('### 5.1 代表性差异点的原因\n', '### 5.1 重跑前代表性差异点的原因\n\n本节法5数据对应旧无符号下界版本，法4结果未改；新法5见第5.2节。\n')
    text = text.replace('**法5在分离区域存在有意的保守偏移', '**旧法5在分离区域存在有意的保守偏移')
    new_section = f'''### 5.2 法5有符号距离重跑结果

保留2 mm半格网格和三次B样条查询，控制值改为原凸块的独立有符号距离采样，移除占据覆盖修正和统一下移。全部963,979状态重跑一次，8线程、批量4096，查询{wall:.6f} s，Unknown为0。旧场、旧CSV和旧性能记录保留。

相对同一FCL参照，超过2 mm预算的状态由941,050个降至7个，最大差由36.641624 mm降至{mm(s['environment_max_abs_error_m'])} mm，平均差由5.265311 mm降至{mm(s['environment_mean_abs_error_m'])} mm。剩余7个索引为64283、115180、123682、142441、238757、307057、648496，与法2/3完全相同；当前严格验收仍未通过。

对这7个状态在新法5获选球心处重算逐凸体三角面距离，新样条同点最大差为{d['max_same_point_bspline_triangle_error_m']*1000:.6f} mm，保存控制值的标量求和也复现正式值。该检查支持剩余大差异包含参照查询间的不一致，但未穷举所有球求独立全局最小值，不能将FCL参照直接改判或把验收写为通过。60个标签差异单列保留。

'''
    text = text.replace('## 6. 当前结果能够支持的结论',new_section+'## 6. 当前结果能够支持的结论')
    paragraph('3. 法2至法5均未通过', '3. 法2至法5仍未通过相对法1B的全量2 mm环境距离差预算，自碰撞均在5 µm内。法4存在大范围代理距离偏差；新法5已由大范围偏差缩小到与法2/3相同的7个异常状态，仍需定位参照差异并解释标签差异。当前不能计算同质量加速比或宣布通用最快方法。')
    paragraph('4. 离线准备采用不同输入起点', '4. 离线准备采用不同输入起点：法4仍复用占据与解析场，新法5独立采样原凸块距离，旧法5的占据复用成本留在历史记录。保存场大小、原生RSS和单轮查询时间分别反映不同资源。')
    paragraph('原正式查询、场文件、标签及性能计时保持不变', '历史正式查询、场、标签和性能记录保留。2026-10-27新增法5有符号控制值建场、4096状态筛选/穷举对照、全量单轮查询、全量误差验收及120状态FCL复查；本文法5表格选用本轮结果。没有修改法1至法4的正式输出，也没有按结果放宽参数或验收预算。')
    REPORT.write_text(text)
    metrics = load(HERE/'previous_metrics.json')
    metrics['historical_method_05_unsigned'] = metrics['methods']['5']
    method = dict(metrics['methods']['5'])
    for key in ['states','threads','batch_size','query_wall_seconds','environment_margin_m','self_margin_m',
                'safe','unsafe','unknown','initialization_seconds','warmup_seconds','output_write_seconds']:
        method[key] = f[key]
    method.update(selected_report=str(formal.relative_to(ROOT)),field_variant='signed_convex_samples',
        distance_is_conservative_lower_bound=False,amortized_microseconds_per_state=avg,
        peak_native_rss_bytes=f['peak_process_rss_bytes'],profile_worker_seconds_sum=fw,
        supplemental_distance_acceptance=r,supplemental_acceptance_report=str(acceptance.relative_to(ROOT)),
        field_metadata_sha256=f['field_metadata_sha256'])
    metrics['methods']['5'] = method
    metrics['historical_method_05_offline_preparation'] = metrics['offline_preparation'].get('5')
    metrics['offline_preparation']['5'] = dict(report=str(preparation.relative_to(ROOT)),recorded_seconds=p['runner_elapsed_seconds'],
        scope='Independent signed convex distance sampling and FP64 control publication',
        bytes=p['field']['field_bytes'],nodes=p['field']['control_count'],
        source_occupancy_reused=False,source_distance_fields_reused=False)
    metrics['method_05_signed_distance_acceptance_checked_at'] = a['checked_at']
    metrics['updated_at'] = datetime.now(ZoneInfo('Asia/Singapore')).isoformat()
    save(ATTACH/'metrics.json',metrics)
    save(HERE/'summary.json',dict(complete=True,preparation_report=str(preparation.relative_to(ROOT)),
        formal_report=str(formal.relative_to(ROOT)),acceptance_report=str(acceptance.relative_to(ROOT)),
        query_seconds=wall,environment=r['overall'],labels=dict(mismatches=r['label_mismatches'],
            reference_unsafe_proxy_safe=r['reference_unsafe_proxy_safe'],reference_safe_proxy_unsafe=r['reference_safe_proxy_unsafe']),
        distance_error_acceptance_passed=False,same_seven_indices_as_methods_02_03=True,
        report_sha256=sha(REPORT),previous_report_sha256=sha(predecessor)))
    print('Comparison updated',REPORT)


if __name__ == '__main__':
    main()
