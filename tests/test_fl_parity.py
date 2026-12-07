"""Parity: wspólny local fit (M3.C) — NSLKDDClient vs in-process helper."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from src.client import build_client
from src.federated_eval import parameters_all_close
from src.server import initial_parameters_from_config
from src.training import client_local_fit_state_dict, load_project_config
from tests.fl_fixtures import integration_fl_config_dict, write_processed, write_shards


def _write_config(tmp_path: Path) -> Path:
    processed = write_processed(tmp_path)
    shards = write_shards(tmp_path)
    cfg = integration_fl_config_dict(tmp_path, processed, shards, num_rounds=1)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.dump(cfg), encoding="utf-8")
    return path


def test_flower_client_fit_matches_client_local_fit_state_dict(tmp_path: Path) -> None:
    from collections import OrderedDict

    import torch
    from flwr.common import parameters_to_ndarrays

    from src.training import LocalModel

    config_path = _write_config(tmp_path)
    cfg = load_project_config(config_path)
    initial = initial_parameters_from_config(config_path, cfg=cfg)
    global_params = [arr.copy() for arr in parameters_to_ndarrays(initial)]
    server_round = 1

    for client_id in range(int(cfg["num_clients"])):
        state_dict, n_sd = client_local_fit_state_dict(
            cfg, client_id, global_params, server_round
        )
        flower = build_client(client_id, config_path)
        params_flower, n_flower, _metrics = flower.fit(
            global_params, {"server_round": server_round}
        )
        assert n_sd == n_flower
        local = LocalModel.from_config(cfg)
        local.set_parameters(params_flower)
        flower_sd = OrderedDict(local.model.state_dict())
        assert len(state_dict) == len(flower_sd)
        for key in state_dict:
            assert torch.allclose(state_dict[key], flower_sd[key], rtol=0.0, atol=1e-6)


def test_parameters_all_close_detects_mismatch() -> None:
    a = [np.array([1.0])]
    b = [np.array([1.0])]
    c = [np.array([2.0])]
    assert parameters_all_close(a, b)
    assert not parameters_all_close(a, c)