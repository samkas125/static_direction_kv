"""The archived slot plan must reproduce the storage and cost figures in the paper."""

import json

import pytest

from static_direction_kv.evaluation import table_cost
from static_direction_kv.panels import ARCH
from static_direction_kv.paths import RESOURCES
from static_direction_kv.runs import hash_file
from static_direction_kv.schedules import intervals
from static_direction_kv.variants import CUT

OLD_KEYS = CUT - 8


def test_old_key_bytes():
    bits = sum(sum(head) for layer in ARCH["slots"] for head in layer)
    assert OLD_KEYS * bits // 8 == 219_303_936


def test_score_macs():
    w = intervals("mra", 1e6)
    macs = [table_cost(w, len(layer[0]), CUT)[1] / OLD_KEYS for layer in ARCH["slots"]]
    assert sum(macs) / len(macs) == pytest.approx(118.50, abs=0.005)


def test_allocation_hash():
    protocol = json.loads((RESOURCES / "protocol.json").read_text())
    assert hash_file(RESOURCES / "allocation.json") == protocol["allocation_sha256"]
