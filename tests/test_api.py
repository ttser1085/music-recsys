from fastapi.testclient import TestClient
from app.main import app


def test_info(client):
    r = client.get('/info')
    assert r.status_code == 200
    body = r.json()
    assert body['service'] == 'music-recsys'
    assert 'content_knn' in body['models']
    assert body['catalog_size'] == 100


def test_forward_ok(client):
    r = client.post('/forward', json={'history': [1, 2], 'model': 'content_knn', 'top_n': 5})
    assert r.status_code == 200
    body = r.json()
    assert body['model'] == 'content_knn'
    assert body['fallback'] is False
    assert len(body['tracks']) == 5
    assert not set(body['tracks']) & {1, 2}


def test_forward_fallback(client):
    r = client.post('/forward', json={'history': [9999]})
    assert r.status_code == 200
    assert r.json()['fallback'] is True


def test_forward_invalid(client):
    r = client.post('/forward', json={'history': 'не список', 'top_n': 0})
    assert r.status_code == 422


def test_delete_history_unauthorized(client):
    client.post('/forward', json={'history': [1, 2]})
    before = client.get('/history').json()
    assert before
    assert client.delete('/history').status_code == 401
    r = client.delete('/history', headers={'Authorization': 'Bearer bad.token'})
    assert r.status_code == 401
    assert client.get('/history').json() == before


def test_delete_history_authorized(client):
    token = client.post('/token', json={'username': 'admin', 'password': 'admin'}).json()['access_token']
    client.post('/forward', json={'history': [1, 2]})
    r = client.delete('/history', headers={'Authorization': f'Bearer {token}'})
    assert r.status_code == 200
    assert client.get('/history').json() == []


def test_delete_history_persists_after_restart(client):
    token = client.post('/token', json={'username': 'admin', 'password': 'admin'}).json()['access_token']
    client.post('/forward', json={'history': [1, 2]})
    r = client.delete('/history', headers={'Authorization': f'Bearer {token}'})
    assert r.status_code == 200
    assert client.get('/history').json() == []

    with TestClient(app) as c2:  # перезапуск: новое приложение, та же БД
        assert c2.get('/history').json() == []


def _make_records(client, n=5):
    for i in range(n):
        client.post('/forward', json={'history': [i + 1]})


def test_history_pagination(client):
    _make_records(client, 5)
    page1 = client.get('/history', params={'limit': 2, 'offset': 0}).json()
    page2 = client.get('/history', params={'limit': 2, 'offset': 2}).json()
    page3 = client.get('/history', params={'limit': 2, 'offset': 4}).json()
    ids = [r['id'] for r in page1 + page2 + page3]
    assert len(ids) == len(set(ids)) == 5
    assert ids == sorted(ids)


def test_history_filter_by_model(client):
    client.post('/forward', json={'history': [1]})
    client.post('/forward', json={'history': [1], 'model': 'toppop'})
    r = client.get('/history', params={'model': 'toppop'})
    assert [x['model'] for x in r.json()] == ['toppop']


def test_history_filter_no_matches(client):
    _make_records(client, 2)
    r = client.get('/history', params={'model': 'toppop'})
    assert r.status_code == 200
    assert r.json() == []

def test_history_invalid_pagination(client):
    assert client.get('/history', params={'limit': 0}).status_code == 422
    assert client.get('/history', params={'offset': -1}).status_code == 422