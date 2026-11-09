"""Regression: ideal endpoint Hermite must not gain rounding-induced tiny lobes."""
import unittest
import mpmath as mp
import single_cell_remez_comparison as comparison


class ExactHermiteEndpointTest(unittest.TestCase):
    def test_width_two_negative_cell(self):
        with mp.workdps(110):
            c=comparison.independent.strings(comparison.hermite(mp.mpf(-4),mp.mpf(-2)))
        result=comparison.audit((-4,-2,{'degree':3,'merged':c},True))
        self.assertEqual(len(result['signed_pieces']),1)
        self.assertEqual(len(result['extrema']),3)
        with mp.workdps(140):
            expected_max=mp.mpf('0.0024367822010144766798034550949907491318310039628604082904078942934656227283709635')
            expected_mean=mp.mpf('0.0012257053642185670877080489093885431623045457188362650208103988022732641078693104')
            self.assertLess(abs(mp.mpf(result['maximum_absolute_error'])/expected_max-1),mp.mpf('1e-65'))
            self.assertLess(abs(mp.mpf(result['mean_absolute_error'])/expected_mean-1),mp.mpf('1e-65'))


if __name__=='__main__':
    unittest.main()
