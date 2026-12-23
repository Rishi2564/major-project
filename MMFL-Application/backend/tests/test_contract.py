import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'MMFL-Application/backend'))

def test_processed_schema_has_expected_modalities():
    # Schema access does not require a GPU or external mamba-ssm package.
    from app.service import MMFLInference
    service = MMFLInference()
    assert len(service.features) == 193
    assert [len(v) for v in service.modalities.values()] == [138, 3, 36, 9, 7]
    assert len(service.reference) == 988

def test_feature_graph_accepts_appended_reference_row():
    from app.service import MMFLInference
    from utils import feature_to_adj
    service = MMFLInference()
    values = service.reference_x.iloc[:2, :3].to_numpy()
    graph = feature_to_adj(values, k_nearest_neighobrs=1, rm_common_neighbors=0)
    assert graph.shape == (2, 2)
