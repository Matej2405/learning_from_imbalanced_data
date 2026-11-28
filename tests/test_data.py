import numpy as np
import pandas as pd

from sdp.data import clean


def test_clean_removes_duplicates_and_inconsistent_rows():
    X = pd.DataFrame({
        "a": [1, 1, 2, 2, 3, 4],
        "b": [5, 5, 6, 6, 7, 8],
        "const": [0, 0, 0, 0, 0, 0],
    })
    y = np.array([0, 0, 0, 1, 1, 0])  # (1,5) dupliciran; (2,6) nekonzistentan
    Xc, yc, info = clean(X, y)

    assert list(Xc.columns) == ["a", "b"]          # konstantni stupac uklonjen
    assert len(Xc) == 3                            # (1,5) jednom, (3,7), (4,8)
    assert info["n_inconsistent_removed"] == 2
    assert info["n_duplicates_removed"] == 1
    assert set(map(tuple, Xc.to_numpy())) == {(1, 5), (3, 7), (4, 8)}
    assert yc.tolist() == [0, 1, 0]
