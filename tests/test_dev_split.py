import json
from pathlib import Path

import pytest

from src.evaluation.split import SPLIT
from src.training.dev_split import DEV_SPLIT


@pytest.mark.skipif(not DEV_SPLIT.exists(), reason="dev split not built")
def test_train_dev_and_test_sheets_are_disjoint_and_cover_the_train_side():
    split = json.loads(SPLIT.read_text())
    dev_split = json.loads(Path(DEV_SPLIT).read_text())
    train, dev, test = set(dev_split["train"]), set(dev_split["dev"]), set(split["test"])
    assert not train & dev
    assert not (train | dev) & test
    assert train | dev == set(split["train"])
