from unittest.mock import Mock

from proving import runner


def test_proves_inputs_that_fit_the_table(monkeypatch):
    inputs = {"tokens": [{"layers": [{"values": [-64, 64]}]}]}
    monkeypatch.setattr(runner, "prepare_activation_inputs", lambda config, rng: inputs)
    prove = Mock(return_value=b"test proof")

    config = {"framework": {
        "name": "th", "input_scale": 8192, "output_scale": 8192, "coefficient_scale": 262144,
    }}
    result = runner.run_proof(config, None, -64, 64, prove)

    prove.assert_called_once()
    assert result == {
        "input_range": {"min": -64, "max": 64, "within_range": True},
        "proof": b"test proof",
    }


def test_stops_before_proving_when_an_input_exceeds_the_table(monkeypatch):
    maximum = 64 + 1 / 8192
    inputs = {"tokens": [{"layers": [{"values": [0, maximum]}]}]}
    monkeypatch.setattr(runner, "prepare_activation_inputs", lambda config, rng: inputs)
    prove = Mock()

    result = runner.run_proof({}, None, -64, 64, prove)

    prove.assert_not_called()
    assert result == {
        "input_range": {"min": 0, "max": maximum, "within_range": False},
        "proof": None,
    }
