"""Independent numerical and saved-artifact checks for the revised experiment."""
import json
import unittest
import mpmath as mp
from numerics import H, f, fp
from uniform_stage import OUT, cell, relative
from uniform_summary import analyze, read_csv


class UniformExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mp.mp.dps=170
        cls.rows=read_csv(OUT/'uniform_interval_stats.csv')
        cls.checks=json.loads((OUT/'precision_checks.json').read_text())

    def test_all_integrals_against_independent_antiderivative(self):
        # For this particular grid every residual was certified single-signed.
        # Only under that precondition may the signed closed-form integral
        # independently validate (not replace) integral(abs(residual)).
        def primitive_negative(x):
            phi=mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)
            Phi=mp.erfc(-x/mp.sqrt(2))/2
            return ((x*x-1)*Phi+x*phi)/2
        for j,row in enumerate(self.rows):
            proof=self.checks['stage1']['intervals'][j]['evaluations'][1]
            self.assertEqual(proof['residual_root_brackets_t'],[])
            self.assertEqual(proof['endpoint_quotient_signs'][0],proof['endpoint_quotient_signs'][1])
            a,b,g,gp,*_=cell(j)
            primitive=primitive_negative if b<=0 else lambda x:-primitive_negative(-x)
            hermite_mean=(g(a)+g(b))/2+H*(gp(a)-gp(b))/12
            independent=abs((primitive(b)-primitive(a))/H-hermite_mean)
            self.assertLessEqual(relative(independent,mp.mpf(row['uniform_interval_mae'])),mp.mpf('1e-90'),j)

    def test_positive_tails_symmetry_and_tied_ranks(self):
        self.assertEqual(len(self.rows),512)
        for j,row in enumerate(self.rows):
            self.assertGreater(mp.mpf(row['uniform_interval_mae']),0)
            self.assertGreater(mp.mpf(row['interval_mean_curvature']),0)
            self.assertEqual(row['uniform_interval_mae'],self.rows[511-j]['uniform_interval_mae'])
            self.assertEqual(row['uniform_mae_rank'],self.rows[511-j]['uniform_mae_rank'])
        self.assertEqual(len(set(r['uniform_mae_rank'] for r in self.rows)),256)
        self.assertEqual(self.rows[255]['uniform_mae_rank'],'1.5')

    def test_adjacent_rank_groups_and_mirror_differences(self):
        # Two tied low-U intervals and two tied high-U intervals require all
        # four cross-group comparisons, and separate same-U differences.
        rows=[]
        for j,(u,e) in enumerate([(1,5),(1,4),(2,3),(2,6)]):
            rows.append({'interval':j,'left':str(j/4),'right':str((j+1)/4),
                'uniform_interval_mae':str(u),'interval_mean_curvature':str(j+1),
                'empirical_mae':str(e),'count':100,'paragraph_count':10})
        _,examples=analyze(self.rows,{'test':rows})
        target=[e for e in examples if e['scope']=='all' and e['threshold']=='primary' and e['x_metric']=='uniform_interval_mae']
        self.assertEqual({(e['interval_a'],e['interval_b']) for e in target if e['kind']=='adjacent_rank_inversion'},{(0,2),(1,2)})
        self.assertEqual({(e['interval_a'],e['interval_b']) for e in target if e['kind']=='same_predictor_empirical_difference'},{(0,1),(2,3)})

    def test_saved_empirical_comparisons_and_weighted_pooling(self):
        rows=read_csv(OUT/'interval_stats.csv');pooled=read_csv(OUT/'pooled_interval_stats.csv')
        self.assertEqual(len(rows),12*512);self.assertEqual(len(pooled),512)
        for r in rows+pooled:
            j=int(r['interval']);self.assertEqual(r['uniform_interval_mae'],self.rows[j]['uniform_interval_mae'])
            self.assertEqual(r['interval_mean_curvature'],self.rows[j]['interval_mean_curvature'])
            if not int(r['count']):
                for f in ['empirical_mae','mae_difference','mae_ratio','sample_max_abs_error','mean_t2_one_minus_t2']:self.assertEqual(r[f],'')
            else:
                e,u=mp.mpf(r['empirical_mae']),mp.mpf(r['uniform_interval_mae'])
                self.assertLessEqual(abs(mp.mpf(r['mae_difference'])-(e-u)),u*mp.mpf('1e-90'))
                self.assertLessEqual(relative(mp.mpf(r['mae_ratio']),e/u),mp.mpf('1e-90'))
        for j,p in enumerate(pooled):
            group=[rows[l*512+j] for l in range(12)]
            n=sum(int(r['count']) for r in group);self.assertEqual(n,int(p['count']))
            if n:
                mean=mp.fsum(mp.mpf(r['sum_abs_error']) for r in group if int(r['count']))/n
                self.assertLessEqual(relative(mean,mp.mpf(p['empirical_mae'])),mp.mpf('1e-95'))

    def test_completed_evidence_and_scope_coverage(self):
        manifest=json.loads((OUT/'manifest.json').read_text())
        self.assertEqual((manifest['stage1'],manifest['stage2']),('complete','complete'))
        self.assertTrue(self.checks['stage1']['all_passed']);self.assertTrue(self.checks['stage2']['all_passed'])
        correlations=read_csv(OUT/'correlations.csv');self.assertEqual(len(correlations),212)
        self.assertEqual(set(r['scope'] for r in correlations),{'all','negative','nonnegative','center'})
        self.assertFalse(any(r['status']=='unresolved' for r in correlations))
        coverage=json.loads((OUT/'coverage.json').read_text())
        self.assertEqual(coverage['pooled']['total'],421982208)


if __name__=='__main__':unittest.main()
