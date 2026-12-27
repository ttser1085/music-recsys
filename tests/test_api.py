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
    assert client.delete('/history').status_code == 401
    r = client.delete('/history', headers={'Authorization': 'Bearer bad.token'})
    assert r.status_code == 401


def test_delete_history_authorized(client):
    token = client.post('/token', json={'username': 'admin', 'password': 'admin'}) \
        .json()['access_token']
    client.post('/forward', json={'history': [1, 2]})
    r = client.delete('/history', headers={'Authorization': f'Bearer {token}'})
    assert r.status_code == 200
    assert client.get('/history').json() == []