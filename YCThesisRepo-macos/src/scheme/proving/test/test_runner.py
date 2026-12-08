from unittest.mock import Mock

import pytest

from proving import runner

_CONFIG = {"framework": {"name": "zktorch", "input_scale": 1, "output_scale": 1}}
_TABLE = {"rows": [{"input_int": value, "output": value} for value in (-1, 0, 1)]}


def test_proves_inputs_that_fit_the_table(monkeypatch):
    inputs = {"tokens": [{"layers": [{"values": [-1, 1]}]}]}
    monkeypatch.setattr(runner, "prepare_activation_inputs", lambda config, rng: inputs)
    prove = Mock(return_value=b"test proof")

    result = runner.run_proof(_CONFIG, None, -1, 1, prove, table=_TABLE)

    prove.assert_called_once()
    assert result == {
        "input_range": {"min": -1, "max": 1, "within_range": True},
        "proof": b"test proof",
        "quantized_input_range": {"min": -1, "max": 1, "within_range": True},
    }


def test_stops_before_proving_when_an_input_exceeds_the_table(monkeypatch):
    inputs = {"tokens": [{"layers": [{"values": [0, 1.1]}]}]}
    monkeypatch.setattr(runner, "prepare_activation_inputs", lambda config, rng: inputs)
    prove = Mock()

    with pytest.raises(ValueError, match="configured input range"):
        runner.run_proof(_CONFIG, None, -1, 1, prove, table=_TABLE)

    prove.assert_not_called()
