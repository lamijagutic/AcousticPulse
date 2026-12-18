import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

from acousticpulse.evaluate import evaluate, official_score


def row(domain, label, score, role='test'):
    return dict(machine='fan', section='00', domain=domain, label=label, role=role, score=str(score))


class EvaluateTest(unittest.TestCase):
    def setUp(self):
        self.rows = [row('source', 'normal', s, 'calibration') for s in (0.1, 0.2, 0.3)]
        self.rows += [row('source', 'normal', s) for s in (0.1, 0.4)]
        self.rows += [row('source', 'anomaly', s) for s in (0.5, 0.2)]
        self.rows += [row('target', 'normal', s) for s in (0.6, 0.3)]
        self.rows += [row('target', 'anomaly', s) for s in (0.9, 0.7)]

    def by_domain(self):
        return {r['domain']: r for r in evaluate(self.rows)}

    def test_dcase_auc_uses_anomalies_from_both_domains(self):
        # Mirrors the official mask (y_domain == d) | (y_true != 0).
        test = [r for r in self.rows if r['role'] == 'test']
        for domain, result in self.by_domain().items():
            if domain == 'pooled':
                continue
            kept = [r for r in test if r['domain'] == domain or r['label'] == 'anomaly']
            expected = roc_auc_score([r['label'] == 'anomaly' for r in kept], [float(r['score']) for r in kept])
            self.assertAlmostEqual(result['auc_dcase'], expected)

    def test_domain_restricted_auc_differs_from_dcase(self):
        source = self.by_domain()['source']
        self.assertAlmostEqual(source['auc'], 0.75)
        self.assertAlmostEqual(source['auc_dcase'], 0.875)

    def test_pooled_auc_definitions_agree(self):
        pooled = self.by_domain()['pooled']
        self.assertAlmostEqual(pooled['auc'], pooled['auc_dcase'])

    def test_official_score_is_harmonic_mean(self):
        results = evaluate(self.rows)
        d = {r['domain']: r for r in results}
        values = [d['source']['auc_dcase'], d['target']['auc_dcase'], d['pooled']['pauc']]
        self.assertAlmostEqual(official_score(results), len(values) / sum(1 / np.asarray(values)))


if __name__ == '__main__':
    unittest.main()
