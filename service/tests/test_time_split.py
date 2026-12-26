import ast
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

NOTEBOOK = Path(__file__).resolve().parents[2] / "ML.ipynb"
DAY = 86400
END_DAY = 287

FUNCTIONS = {
    "collect",
    "build_positive_pairs",
    "build_interaction_matrices",
    "build_seen_mask",
    "fit_popular",
    "build_feature_context",
}

ASSIGNMENTS = {
    "CLEAN_LISTENS_PATH",
    "listens",
    "POSITIVE_DAILY_PATH",
    "positive_daily",
}


@pytest.fixture(scope="module")
def preparation_code():
    if not NOTEBOOK.exists():
        pytest.skip("Для проверки подготовки нужен исходный ML.ipynb")

    notebook = json.loads(NOTEBOOK.read_text())
    nodes = []

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue

        try:
            tree = ast.parse("".join(cell["source"]))
        except SyntaxError:
            continue

        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS:
                nodes.append(node)
            elif isinstance(node, ast.Assign):
                if any(
                    isinstance(target, ast.Name) and target.id in ASSIGNMENTS
                    for target in node.targets
                ):
                    nodes.append(node)

    module = ast.Module(body=nodes, type_ignores=[])
    return compile(module, str(NOTEBOOK), "exec")


@pytest.fixture
def events():
    return pl.DataFrame({
        "uid": [1, 1, 2, 2, 3, 3, 1],
        "item_id": [10, 20, 20, 30, 10, 30, 30],
        "timestamp": np.array([280, 281, 282, 283, 284, 285, 286]) * DAY,
        "played_ratio_pct": [80, 80, 80, 80, 80, 80, 20],
        "event_type": ["listen"] * 7,
    })


def snapshot(code, events):
    namespace = {
        "np": np,
        "pl": pl,
        "csr_matrix": csr_matrix,
        "normalize": normalize,
        "SECONDS_PER_DAY": DAY,
        "MIN_PLAYED_RATIO": 50,
        "DATA_DIR": Path("."),
        "ARTIFACT_DIR": Path("."),
        "raw": events.lazy(),
        "cached_parquet": lambda query, path: query,
    }
    exec(code, namespace)

    pairs = namespace["build_positive_pairs"](END_DAY)
    users = pl.DataFrame({"uid": [1, 2, 3]}).with_row_index("user_idx")
    items = pl.DataFrame({"item_id": [10, 20, 30]}).with_row_index("item_idx")

    context = {
        "end_day": END_DAY,
        "pairs": pairs,
        "user_index": users,
        "item_index": items,
        "matrices": namespace["build_interaction_matrices"](pairs, users, items),
        "seen": namespace["build_seen_mask"](users, items, END_DAY),
        "item_artist": csr_matrix(
            [[1, 0], [0, 1], [1, 0]], dtype=np.float32
        ),
    }

    pop7 = namespace["fit_popular"](context, 7)
    pop30 = namespace["fit_popular"](context, 30)
    features = namespace["build_feature_context"](context, pop7, pop30)
    return context, features


def test_future_events_do_not_change_history(preparation_code, events):
    future = pl.DataFrame(
        [
            (1, 10, END_DAY * DAY, 100, "listen"),
            (2, 10, END_DAY * DAY + 1, 100, "listen"),
            (4, 40, (END_DAY + 1) * DAY, 100, "listen"),
            (1, 40, (END_DAY + 2) * DAY, 100, "listen"),
            (3, 20, (END_DAY + 1) * DAY, 100, "like"),
        ],
        schema=events.schema,
        orient="row",
    )

    before, features_before = snapshot(preparation_code, events)
    after, features_after = snapshot(
        preparation_code, pl.concat([events, future])
    )

    assert before["pairs"].sort(["uid", "item_id"]).equals(
        after["pairs"].sort(["uid", "item_id"])
    )

    for name in before["matrices"]:
        assert (before["matrices"][name] != after["matrices"][name]).nnz == 0

    assert (before["seen"] != after["seen"]).nnz == 0

    for name in ("pop7", "pop30"):
        for field in ("scores", "ranking"):
            np.testing.assert_array_equal(
                features_before[name][field],
                features_after[name][field],
            )

    assert (
        features_before["artist_profile"] != features_after["artist_profile"]
    ).nnz == 0

    assert before["matrices"]["binary"][0, 2] == 0
    assert before["seen"][0, 2] == 1


def test_historical_listen_changes_matrix(preparation_code, events):
    historical = pl.DataFrame(
        [(2, 10, (END_DAY - 1) * DAY, 80, "listen")],
        schema=events.schema,
        orient="row",
    )

    before, _ = snapshot(preparation_code, events)
    after, _ = snapshot(
        preparation_code, pl.concat([events, historical])
    )

    assert before["matrices"]["binary"][1, 0] == 0
    assert after["matrices"]["binary"][1, 0] == 1