import os
os.environ['AUTH_ENABLED']='false'
from app.flask_app import app


def test_core_pages_render():
    app.config.update(TESTING=True)
    with app.test_client() as client:
        for path in ['/dashboard','/inspection','/model-performance','/dataset','/training','/advanced','/review-queue','/mlops','/settings','/reports']:
            response=client.get(path)
            assert response.status_code == 200, (path, response.status_code, response.data[:200])


def test_unified_camera_on_inspection_and_advanced():
    app.config.update(TESTING=True)
    with app.test_client() as client:
        for path in ['/inspection?scan_type=live', '/advanced']:
            response = client.get(path)
            assert response.status_code == 200
            assert b'Universal Live Camera Inspection' in response.data
            assert b'id="qcUseCameraBtn"' in response.data
            assert b'unified_camera.js' in response.data
            assert response.headers.get('Permissions-Policy') == 'camera=(self)'
            assert 'no-store' in response.headers.get('Cache-Control', '')


def test_old_camera_urls_redirect_to_unified_inspection():
    app.config.update(TESTING=True)
    with app.test_client() as client:
        for path in ['/phone-camera', '/live-camera']:
            response = client.get(path)
            assert response.status_code == 302
            assert '/inspection' in response.headers['Location']


def test_mobile_inspection_is_same_page_not_redirected():
    app.config.update(TESTING=True)
    iphone = {'User-Agent': 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) Mobile/15E148 Safari/604.1'}
    android = {'User-Agent': 'Mozilla/5.0 (Linux; Android 15; Pixel 9) AppleWebKit/537.36 Mobile Safari/537.36'}
    with app.test_client() as client:
        for headers in [iphone, android]:
            response = client.get('/inspection?scan_type=live', headers=headers)
            assert response.status_code == 200
            assert b'Universal Live Camera Inspection' in response.data


def test_health_and_metrics_api():
    app.config.update(TESTING=True)
    with app.test_client() as client:
        health=client.get('/api/health')
        assert health.status_code in {200,503}
        metrics=client.get('/api/v1/metrics')
        assert metrics.status_code == 200
        assert 'map50_95' in metrics.get_json()


def test_unknown_export_is_404():
    app.config.update(TESTING=True)
    with app.test_client() as client:
        assert client.get('/exports/nope').status_code == 404


def test_redundant_and_sensitive_configuration_text_is_not_rendered():
    app.config.update(TESTING=True)
    forbidden = [
        b'Apply targeted augmentation/oversampling',
        b'This same camera works on laptop',
        b'Drift Interpretation',
        b'Potential drift detected',
        b'Model and integration configuration',
        b'Roboflow API key',
        b'Flask secret key',
        b'Optional environment variables',
        b'SMTP_PASSWORD',
        b'LLM_API_KEY',
        b'QC_API_KEY',
    ]
    with app.test_client() as client:
        for path in ['/model-performance', '/inspection', '/advanced', '/settings']:
            response = client.get(path)
            assert response.status_code == 200
            for text in forbidden:
                assert text not in response.data, (path, text)


def test_settings_rejects_hidden_environment_updates():
    app.config.update(TESTING=True)
    with app.test_client() as client:
        response = client.post('/settings', data={'action': 'env'}, follow_redirects=True)
        assert response.status_code == 200
        assert b'Unsupported settings action' in response.data
