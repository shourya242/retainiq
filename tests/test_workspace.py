import unittest
from src.workspace import historical_queue, build_queue, queue_view
from src.data import load_data, validate_features
class WorkspaceTests(unittest.TestCase):
    def test_holdout_queue(self):
        q=historical_queue()
        self.assertEqual(len(q),635)
        self.assertEqual(int(q.retention_review.sum()),140)
        pending=queue_view(q,set())
        self.assertEqual(len(pending),140)
        rid=pending.iloc[0].record
        self.assertEqual(len(queue_view(q,{rid})),139)
        self.assertEqual(len(queue_view(q,{rid},"Reviewed")),1)
        self.assertEqual(len(queue_view(q,set(),"All records",rid)),1)
    def test_import(self):
        q=build_queue(validate_features(load_data().head(5)))
        self.assertEqual(len(q),5)
        self.assertEqual(q.record.nunique(),5)
        self.assertTrue(q.record.str.startswith("IMP-").all())
