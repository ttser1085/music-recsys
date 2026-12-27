import json
import os
import tempfile

os.environ['JWT_SECRET'] = 'test-secret'
os.environ['DATABASE_URL'] = 'sqlite:///' + os.path.join(tempfile.mkdtemp(), 'test.db')

ART_DIR = tempfile.mkdtemp()
os.environ['ARTIFACTS_DIR'] = ART_DIR

import numpy as np
import pytest
from fastapi.testclient import TestClient

rng = np.random.RandomState(42)
item_ids = np.arange(1, 101)
E = rng.rand(100, 8).astype(np.float32)
E /= np.linalg.norm(E, axis=1, keepdims=True)
np.savez(os.path.join(ART_DIR, 'catalog_embeddings.npz'), item_ids=item_ids, embeddings=E)
np.save(os.path.join(ART_DIR, 'toppop_item_ids.npy'), item_ids)
with open(os.path.join(ART_DIR, 'model_meta.json'), 'w') as f:
    json.dump({'models': ['content_knn', 'toppop']}, f)


from app.database import Base, engine
from app.main import app

@pytest.fixture()
def client():
    Base.metadata.create_all(engine)
    with TestClient(app) as c:
        yield c
    Base.metadata.drop_all(engine)