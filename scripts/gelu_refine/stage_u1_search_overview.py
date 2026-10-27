"""Stage both overview variants for the completed U1 search; never publish."""
import json
import subprocess
import sys
from pathlib import Path
import run as runner

def main():
    out=Path(sys.argv[1]).resolve()
    assert json.loads((out/'search_complete.json').read_text())['all_audits_passed']
    plan=json.loads((out/'search_plan.json').read_text())
    parent_id=plan.get('parent_id','U1');outside_width=plan.get('outside_width',1)
    previous=runner.ROOT/'output/gelu-overview-parent-comparison-2026-10-06'
    layout=json.loads((previous/'grouped_layout.json').read_text())
    group=dict(title=plan.get('group_title','I 組｜從 U1 獨立出發：不均勻 interval 搜尋'),description='',panels=[])
    if plan.get('extension_provenance'):
        complete=json.loads((out/'search_complete.json').read_text())
        group['title']=group['title'].split('：')[0]+f'：{len(plan["experiments"])}組測試、{len(complete["winners"])}組達標'
    added_groups=[group]
    if plan.get('group_definitions'):
        added_groups=[dict(title=g['title'],description='',panels=[]) for g in plan['group_definitions']]
        groups_by_key={g['key']:added_groups[i] for i,g in enumerate(plan['group_definitions'])}
    cmd=[sys.executable,str(runner.HERE/'extend_overview.py'),'--previous',str(previous),'--output',str(out/'extended')]
    for item in plan['experiments']:
        item_parent=item.get('parent_id',parent_id);item_outside=item.get('outside_width',outside_width)
        if plan.get('group_definitions'):group=groups_by_key[item['group_key']]
        setting='；'.join(f'[{a},{b}] interval={h}' for a,b,h in (s.split(':') for s in item['sections']))
        title=f'U1 → {item["id"]}｜{setting}；其餘 1'
        if 'widths' in item:
            widths=' / '.join(f'{x:g}' for x in item['widths'])
            title=f'U1 → {item["id"]}｜[-3,3] 每 1 單位依序 interval={widths}；其餘 1'
        if 'nodes_file' in item:title=f'{item_parent} → {item["id"]}｜{item["title"]}；其餘 {item_outside}'
        if 'count_domain' in plan:
            title+=f'；區域共 {item["local_cells"]} 格'
        stats=json.loads((out/item['id']/'integration_validation.json').read_text())
        largest=max(float(r['uniform_interval_mae'])*1e6 for r in stats if r['condition']=='refined')
        limit=max(plan.get('minimum_ymax',150),largest*1.2)
        if item.get('overview_same_as'):
            layout.setdefault('aliases',[]).append(dict(condition=item['id'],same_as=item['overview_same_as']))
        else:
            group['panels'].append(dict(id=item['id'],condition=item['id'],parent=item_parent,title=title,ymax=limit,adaptive_tick_labels=True,center_tick_labels=True,adaptive_root_labels=True))
        cmd += ['--experiment',str(out/item['id']),'--title',title]
    layout['groups'].extend(added_groups)
    runner.save(out/'grouped_layout.json',layout)
    subprocess.run(cmd,check=True)
    for script,args in [
        ('plot_grouped.py',['--source',out/'extended','--layout',out/'grouped_layout.json','--output',out/'absolute']),
        ('plot_signed_grouped.py',['--source',out/'absolute','--base-pdf',out/'absolute/overview.pdf','--output',out/'signed']),
        ('audit_overview_geometry.py',['--source',out/'absolute','--previous',previous]),
        ('audit_overview_geometry.py',['--source',out/'signed','--previous',runner.ROOT/'output/gelu-overview-signed-parent-comparison-2026-10-06']),
        ('check_overview_alignment.py',['--absolute-source',out/'absolute','--signed-source',out/'signed','--absolute-pdf',out/'absolute/overview.pdf','--signed-pdf',out/'signed/overview.pdf','--output',out/'pair_alignment.json']),
    ]:
        subprocess.run([sys.executable,str(runner.HERE/script),*map(str,args)],check=True)

if __name__=='__main__':main()
