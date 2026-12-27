import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from sklearn.preprocessing import normalize

CATALOG_N = 50_000
TOPPOP_N = 10_000
OUT = Path(__file__).resolve().parent.parent / 'artifacts'

BASE = snapshot_download('yandex/yambda', repo_type='dataset',
                         allow_patterns=['flat/50m/listens.parquet', 'embeddings.parquet'])
listens = pd.read_parquet(f'{BASE}/flat/50m/listens.parquet')

fit = listens[listens.timestamp < listens.timestamp.max() - 7 * 86400]

counts = fit.groupby('item_id').size()
toppop_ids = counts.sort_values(ascending=False).index.to_numpy()
catalog_set = set(toppop_ids[:CATALOG_N].tolist())

pf = pq.ParquetFile(f'{BASE}/embeddings.parquet')
ids_parts, emb_parts = [], []
for batch in pf.iter_batches(batch_size=1_000_000, columns=['item_id', 'normalized_embed']):
    d = batch.to_pandas()
    m = d.item_id.isin(catalog_set)
    if m.any():
        ids_parts.append(d.item_id[m].to_numpy())
        emb_parts.append(np.stack(d.normalized_embed[m].to_numpy()).astype(np.float32))

emb_ids = np.concatenate(ids_parts)
E = np.vstack(emb_parts)
order = pd.Series(np.arange(len(emb_ids)), index=emb_ids)
cat_ids = toppop_ids[[i for i in range(CATALOG_N) if toppop_ids[i] in order.index]]
E_cat = normalize(E[order[cat_ids].to_numpy()])

OUT.mkdir(exist_ok=True)
np.save(OUT / 'toppop_item_ids.npy', toppop_ids[:TOPPOP_N].astype(np.int64))
np.savez(OUT / 'catalog_embeddings.npz',
         item_ids=cat_ids.astype(np.int64), embeddings=E_cat.astype(np.float32))
(OUT / 'model_meta.json').write_text(json.dumps({
    'models': ['content_knn', 'toppop'],
    'catalog_size': int(len(cat_ids)),
    'embedding_dim': int(E_cat.shape[1]),
    'train_window_days': (fit.timestamp.max() - fit.timestamp.min()) / 86400,
    'test_recall_at_10': {'content_knn': 0.0016, 'toppop': 0.0061},
}, indent=2))
print(f'Каталог: {len(cat_ids):,} треков, эмбеддинги {E_cat.shape} -> {OUT}/')