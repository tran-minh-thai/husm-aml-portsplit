from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import chain_multiplicity as cm  # noqa: E402


def test_multiplicity_by_hand():
    # account 2: in from 1 and 3 (2), out to 4, 5, 4 (3) -> 6 paths; account 6: in from 5 (1), out to 1 (1) -> 1
    e = pd.DataFrame({"src": [1, 3, 2, 2, 2, 5, 6], "dst": [2, 2, 4, 5, 4, 6, 1]})
    prod, laundering = cm.multiplicity(e, {2, 6, 3}, marked={3})
    assert sorted(prod.tolist()) == [1, 6]
    assert laundering == 1                      # account 3 is laundering: left out of the background, counted apart


def test_multiplicity_refuses_an_account_without_both_sides():
    e = pd.DataFrame({"src": [1, 2], "dst": [2, 4]})
    with pytest.raises(SystemExit):
        cm.multiplicity(e, {2, 4}, marked=set())   # account 4 has no outgoing transaction
