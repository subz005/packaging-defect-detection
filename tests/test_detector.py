from pathlib import Path
import pytest
import app.detector as detector


def test_model_health_reports_existing_model():
    health=detector.model_health(load_model=False)
    assert 'model_exists' in health and 'thresholds' in health


def test_missing_model_has_graceful_error(monkeypatch, tmp_path):
    detector.reset_local_model()
    monkeypatch.setattr(detector, 'find_model_path', lambda: tmp_path/'missing.pt')
    with pytest.raises(RuntimeError, match='missing'):
        detector.get_local_model()
    detector.reset_local_model()


def test_real_model_single_image_integration():
    image=Path(__file__).resolve().parents[1]/'Test Images'/'Carton Box.png'
    result=detector.process_image(image, product_hint='Carton Box', log=False)
    assert result['status'] in {'PASS','FAIL','REVIEW'}
    assert result['inference_ms'] > 0
    assert 'conveyor' in result and 'ai_summary' in result
