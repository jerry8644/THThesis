"""Publish an audited, visually inspected pair, preserving its prior archive."""
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
import run as runner

def main():
    out=Path(sys.argv[1]).resolve();root=runner.ROOT
    assert json.loads((out/'pair_alignment.json').read_text())['passed']
    assert json.loads((out/'visual_validation.json').read_text())['passed']
    plan=json.loads((out/'search_plan.json').read_text())
    targets=[('absolute','gelu-overview-parent-comparison-2026-10-06','gelu_overview_parent_comparison_2026-10-06'),('signed','gelu-overview-signed-parent-comparison-2026-10-06','gelu_overview_signed_parent_comparison_2026-10-06')]
    for _,_,stem in targets:
        assert (out/'previous_overview/pdf'/f'{stem}.pdf').read_bytes()==(root/'output/pdf'/f'{stem}.pdf').read_bytes(), 'Published PDF changed since backup'
    for kind,name,stem in targets:
        dest=root/'output'/name
        shutil.copytree(out/kind,dest,dirs_exist_ok=True)
        for alias in ['validation.json','section_style_validation.json']:shutil.copy2(dest/'geometry_validation.json',dest/alias)
        shutil.copy2(out/'extended/manifest.json',dest/'extension_manifest.json')
        for f in ['search_plan.json','search_plan.sha256','search_results.json','search_complete.json','RESULTS.md','comparison.csv','visual_validation.json']:
            shutil.copy2(out/f,dest/f)
        for f in out.glob('initial_*'):
            if f.is_file():shutil.copy2(f,dest/f.name)
        if (out/'comparison_summary.json').exists():shutil.copy2(out/'comparison_summary.json',dest/'comparison_summary.json')
        if (out/'plan_history').is_dir():shutil.copytree(out/'plan_history',dest/'plan_history',dirs_exist_ok=True)
        if (out/'source_searches').is_dir():shutil.copytree(out/'source_searches',dest/'source_searches',dirs_exist_ok=True)
        for directory in ['heldout','frozen_search','data','lookup_tables']:
            if (out/directory).is_dir():shutil.copytree(out/directory,dest/directory,dirs_exist_ok=True)
        if (out/'selection_validation.json').exists() and (out/'fidelity').is_dir():
            diagnostic=dest/'recursive_frequency'/out.name
            diagnostic.mkdir(parents=True,exist_ok=True)
            for directory in ['search','fidelity']:
                shutil.copytree(out/directory,diagnostic/directory,dirs_exist_ok=True)
            for name in ['protocol.json','protocol.sha256','selection_validation.json','standard_rerun_validation.json','uniform_control_provenance.json','fidelity_cases.json','comparison_summary.json','completion_evidence.json','RESULTS.md']:
                shutil.copy2(out/name,diagnostic/name)
        for f in ['root_search_history.json','reused_reference.json','scope.json','completion_evidence.json','rounding_references.json','power2_validation.json','protocol.json','protocol.sha256','candidate_freeze.json','candidate_freeze.sha256','strategy_summary.json','strategy_validation.png']:
            if (out/f).exists():shutil.copy2(out/f,dest/f)
        for f in ['display_scope_summary.json','display_scope_amendment.json','execution_freeze.json','per_cell_comparison.csv','comparison.pdf','comparison.png','comparison.svg','cost_validation.json','lookup_table_validation.json','storage_rounding_bounds.json','join_validation.json','original_kernel_crosscheck.json','svd_validation.json','training.npz','remez_fit.json']:
            if (out/f).exists():shutil.copy2(out/f,dest/f)
        (dest/'RESULTS.txt').write_text((out/'RESULTS.md').read_text())
        for item in plan['experiments']:shutil.copytree(out/item['id'],dest/'experiments'/item['id'],dirs_exist_ok=True)
        if (out/'nodes').is_dir():shutil.copytree(out/'nodes',dest/'nodes',dirs_exist_ok=True)
        if (runner.HERE/'report_u1_irregular.py').exists():shutil.copy2(runner.HERE/'report_u1_irregular.py',dest/'source/report_u1_irregular.py')
        for f in ['audit.py','audit_overview_geometry.py','check_overview_alignment.py','extend_overview.py','search_u1_nonuniform.py','search_node_methods.py','append_local_candidate.py','refine_local_ppl_root.py','refine_b0_local_ppl.py','refine_parent_local_ppl.py','collect_parent_local_searches.py','report_power2_check.py','refine_u1_strategy.py','validate_strategy_heldout.py','report_u1_strategy_replication.py','plot_u1_strategy_replication.py','report_parent_local_search.py','report_local_search.py','stage_u1_search_overview.py','report_u1_mixed.py','report_u1_ten_methods.py','report_b0_node_methods.py','publish_search_overview.py']:
            shutil.copy2(runner.HERE/f,dest/'source'/f)
        shutil.copy2(runner.HERE/'README.txt',dest/'source/README.txt')
        for f in ['run_u1_remez.py','remez_cubic.py','remez_native.cpp','finish_u1_remez.py','run_shared_shapes.py','polynomial_gelu.py','shared_shapes_native.cpp','finish_shared_shapes.py']:
            if (runner.HERE/f).exists():shutil.copy2(runner.HERE/f,dest/'source'/f)
        for f in ['adaptive_frequency.py','check_output_fidelity.py','report_output_fidelity.py','finish_recursive_frequency.py','report_recursive_frequency.py']:
            if (runner.HERE/f).exists():shutil.copy2(runner.HERE/f,dest/'source'/f)
        shutil.copy2(root/'AGENTS.md',dest/'source/AGENTS.md')
        shutil.copy2(dest/'overview.pdf',root/'output/pdf'/f'{stem}.pdf')
    shutil.copy2(out/'grouped_layout.json',runner.HERE/'grouped_layout_deduplicated.json')
    subprocess.run([sys.executable,str(runner.HERE/'check_overview_alignment.py')],check=True)
    for _,name,stem in targets:
        dest=root/'output'/name
        shutil.copy2(root/'output/gelu_overview_pair_alignment_2026-10-06.json',dest/'pair_alignment.json')
        runner.save(dest/'artifact_hashes.json',{str(p.relative_to(dest)):runner.sha(p) for p in dest.rglob('*') if p.is_file() and p!=dest/'artifact_hashes.json'})
        with zipfile.ZipFile(root/'output'/f'{stem}.zip','w',zipfile.ZIP_DEFLATED) as archive:
            for p in dest.rglob('*'):
                if p.is_file():archive.write(p,arcname=str(Path(name)/p.relative_to(dest)))
        with zipfile.ZipFile(root/'output'/f'{stem}.zip') as archive:assert archive.testzip() is None
    print('Published both verified overviews and ZIPs.',flush=True)

if __name__=='__main__':main()
