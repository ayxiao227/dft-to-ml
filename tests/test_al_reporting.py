import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.active_learning.config import canonical
from src.active_learning.evaluation import metrics
from src.active_learning.experiment import initialize
from src.active_learning.state import Store
from src.active_learning.runner import run,select
from src.active_learning.finalization import finalize
from src.active_learning.reporting import report
from src.active_learning.reporting import plt
from src.active_learning.saved_predictions import json_rows, saved_predictions
from test_al_state import fixture


def close_figure(figure, _name, _outputs):
    plt.close(figure)


class Reporting(unittest.TestCase):
    def test_metric_edges_and_sign(self):
        a=metrics([1],[3],[0]);self.assertEqual(a['MAE_eV'],2);self.assertIsNone(a['R2']);self.assertIsNone(a['uncertainty_error_spearman'])
        a=metrics([1,1],[2,3],[0,0]);self.assertIsNone(a['R2']);self.assertEqual(a['P90_AE_eV'],1.9)
        with self.assertRaises(ValueError):metrics([1],[float('nan')])

    def test_finalization_retry_no_fit_and_no_second_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);c=fixture(root);c['acquisition']['strategies']=['random'];experiment=initialize(c,root/'experiment')
            with Store(experiment) as s:run(s)
            for failpoint in ['after_finalization_freeze','after_artifact_rename','before_database_commit']:
                with Store(experiment) as s:
                    with self.assertRaises(RuntimeError):finalize(s,failpoint)
            with Store(experiment) as s,patch('src.active_learning.models.fit',side_effect=AssertionError('No fitting allowed')):
                result=finalize(s);self.assertEqual(result['status'],'completed')
                with patch('src.active_learning.oracle.EvaluationOracle.read',side_effect=AssertionError('No new final access')), patch(
                        'src.active_learning.models.predict',side_effect=AssertionError('No model prediction allowed')):
                    self.assertEqual(finalize(s),result)
                    output=report(s);self.assertTrue(Path(output['report']).exists())
                    self.assertEqual(report(s),output)
                with self.assertRaises(ValueError):select(s,0,'random')
                self.assertGreater(len(list(Path(output['report']).parent.glob('*.svg'))),0)
                manifest=json.loads((experiment/'final/manifest.json').read_text())
                self.assertEqual(len(manifest['checkpoints']), 3)
                predictions=list(json_rows(experiment/manifest['checkpoints'][0]['path'], chunk_size=13))
                self.assertAlmostEqual(predictions[0]['residual_ev'],predictions[0]['predicted_gap_ev']-predictions[0]['observed_gap_ev'])

    def test_progress_reporting_legacy_equivalence_and_shard_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = fixture(root)
            config['acquisition']['strategies'] = ['random']
            experiment = initialize(config, root/'experiment')
            with Store(experiment) as s:
                run(s)
                with self.assertRaisesRegex(RuntimeError, 'after_final_checkpoint'):
                    finalize(s, 'after_final_checkpoint')
                self.assertGreater(len(s.rows("SELECT * FROM metrics WHERE partition='final'")), 0)
                cp = s.rows('SELECT * FROM checkpoints ORDER BY repeat,strategy,round')
                # The report reads only saved validation rows during finalization.
                with patch('src.active_learning.reporting._savefig', side_effect=close_figure):
                    unfinished = Path(report(s)['report']).parent
                self.assertNotIn(',final,', (unfinished/'predictions.csv').read_text())
                self.assertNotIn(',final,', (unfinished/'metrics.csv').read_text())
            with Store(experiment) as s:
                from src.active_learning import models
                with patch.object(models, 'predict', wraps=models.predict) as predict:
                    finished = finalize(s)
                self.assertEqual(predict.call_count, 2)
                manifest_path = experiment/'final/manifest.json'
                manifest = json.loads(manifest_path.read_text())
                last = experiment/manifest['checkpoints'][-1]['path']
                original = last.read_bytes()
                last.unlink()
                with self.assertRaisesRegex(ValueError, 'Artifact hash/path changed'):
                    finalize(s)
                last.write_bytes(original + b' ')
                with self.assertRaisesRegex(ValueError, 'Artifact hash/path changed'):
                    list(saved_predictions(s, cp, True))
                last.write_bytes(original)
                original = manifest_path.read_bytes()
                manifest_path.write_bytes(b'{}')
                with self.assertRaisesRegex(ValueError, 'Artifact hash/path changed'):
                    finalize(s)
                manifest_path.write_bytes(original)
                new = list(saved_predictions(s, cp, True))
                with patch('src.active_learning.reporting._savefig', side_effect=close_figure):
                    with self.assertRaisesRegex(RuntimeError, 'after_artifact_rename'):
                        report(s, failpoint='after_artifact_rename')
                    latest = Path(report(s)['report']).parent
                    self.assertEqual(Path(report(s)['report']).parent, latest)
                # Recreate the old shape from the same rows to check exact CSV compatibility.
                with s.transaction():
                    sha = s.artifact('final/predictions.json', canonical([r for r in new if r['partition']=='final']).encode(), 'final_predictions')
                    s.set_meta('finalization', {**{k:v for k,v in finished.items() if k not in ('version','manifest_sha256')}, 'predictions_sha256':sha})
                read_text = Path.read_text

                def no_whole_history(path, *args, **kwargs):
                    if path.name == 'predictions.json':
                        self.fail('Legacy prediction array read in one operation')
                    return read_text(path, *args, **kwargs)

                with patch.object(Path, 'read_text', no_whole_history), patch('src.active_learning.reporting._savefig', side_effect=close_figure):
                    old = Path(report(s)['report']).parent
                    self.assertEqual(list(saved_predictions(s, cp, True)), new)
                for name in ('predictions.csv', 'metrics.csv'):
                    self.assertEqual((old/name).read_bytes(), (latest/name).read_bytes())

    def test_incremental_json_parser_across_chunk_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'predictions.json'
            rows = [{'id': str(i), 'note': 'objects can contain brackets ] and commas ,'} for i in range(1000)]
            path.write_text(json.dumps(rows))
            self.assertEqual(list(json_rows(path, chunk_size=17)), rows)
            for malformed in ('[{"id": 1},]', '[{"id": 1} {"id": 2}]', '[{}]x', '[{}', '[{"id":'):
                path.write_text(malformed)
                with self.assertRaises(ValueError):
                    list(json_rows(path, chunk_size=2))
