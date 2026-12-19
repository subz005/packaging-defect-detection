import io

import pytest

import app.flask_app as web
from app import advanced_features
from app.db import get_conn


@pytest.fixture
def accounts(monkeypatch):
    """Sign-in switched on, with one configured password and two left blank as in .env.example."""
    monkeypatch.setenv('ADMIN_PASSWORD', 'a chosen password')
    monkeypatch.setenv('MANAGER_PASSWORD', '')
    monkeypatch.delenv('OPERATOR_PASSWORD', raising=False)
    monkeypatch.delenv('ADMIN_USERNAME', raising=False)
    monkeypatch.delenv('QC_API_KEY', raising=False)
    monkeypatch.setattr(web, 'AUTH_ENABLED', True)
    with get_conn() as conn:
        conn.execute('DELETE FROM users')
    return advanced_features.ensure_users()


def sign_in(client, username, password, target=''):
    return client.post(f'/login?next={target}', data={'username': username, 'password': password})


def upload(client, name, content, **options):
    return client.post('/api/v1/inspect', data={'image': (io.BytesIO(content), name)}, **options)


def test_blank_passwords_become_random_ones(accounts):
    assert set(accounts) == {'manager', 'operator'}
    login = advanced_features.authenticate_user
    assert login('manager', '') is None
    assert login('manager', 'Manager@123') is None
    assert login('manager', accounts['manager'])['role'] == 'quality_manager'
    assert login('admin', 'a chosen password')['role'] == 'admin'
    assert login('nobody', 'x') is None


def test_configured_passwords_can_be_changed_and_restarts_change_nothing(accounts, monkeypatch):
    assert advanced_features.ensure_users() == {}
    assert advanced_features.authenticate_user('operator', accounts['operator'])
    monkeypatch.setenv('ADMIN_PASSWORD', 'a newer password')
    advanced_features.ensure_users()
    assert advanced_features.authenticate_user('admin', 'a newer password')
    assert advanced_features.authenticate_user('admin', 'a chosen password') is None


def test_old_password_hashes_are_replaced(accounts):
    with get_conn() as conn:
        conn.execute("UPDATE users SET password_hash=? WHERE username='manager'", ('0' * 64,))
    assert set(advanced_features.ensure_users()) == {'manager'}


@pytest.mark.parametrize('target', ['https://evil.example/', '//evil.example/', '/%5Cevil.example/'])
def test_sign_in_never_leads_to_another_site(accounts, target):
    with web.app.test_client() as client:
        assert sign_in(client, 'admin', 'a chosen password', target).headers['Location'] == '/dashboard'
        assert sign_in(client, 'admin', 'a chosen password', '/reports').headers['Location'] == '/reports'


def test_nothing_is_served_without_signing_in(accounts, monkeypatch):
    with web.app.test_client() as client:
        for path in ('/dashboard', '/uploads/x.jpg', '/captures/qc.db', '/outputs/x.jpg'):
            assert client.get(path).status_code == 302, path
        assert client.get('/api/v1/metrics').status_code == 401
        assert upload(client, 'x.png', b'').status_code == 401
        assert client.get('/api/health').status_code == 200
        monkeypatch.setenv('QC_API_KEY', 'test-key')
        assert client.get('/api/v1/metrics', headers={'X-API-Key': 'wrong'}).status_code == 401
        assert client.get('/api/v1/metrics', headers={'X-API-Key': 'test-key'}).status_code == 200


def test_the_database_cannot_be_downloaded(tmp_path, monkeypatch):
    monkeypatch.setattr(web, 'CAPTURE_DIR', tmp_path)
    for name in ('qc.db', 'frame.jpg'):
        (tmp_path / name).write_bytes(b'x')
    with web.app.test_client() as client:
        assert client.get('/captures/qc.db').status_code == 404
        assert client.get('/captures/frame.jpg').status_code == 200


def test_web_pages_are_not_accepted_as_images():
    before = set(web.UPLOAD_DIR.iterdir())
    with web.app.test_client() as client:
        response = upload(client, 'page.html', b'<script>alert(1)</script>')
    assert response.status_code == 400 and '.html' in response.get_json()['error']
    assert set(web.UPLOAD_DIR.iterdir()) == before
