import csv
from pathlib import Path

import numpy as np
import yaml

from fintech_mmkp.models import ModelConfig


class SimulationMMKP:
    def __init__(self, config_path: str, output_path: str, seed: int | None = None):
        with open(config_path, mode="r", encoding="utf-8") as cfg_file:
            raw_config = yaml.safe_load(cfg_file)
            self.config = ModelConfig.from_dict(raw_config)

        self.seed = seed
        self.output_path = Path(output_path)
        self.rng = np.random.default_rng(seed=seed)

    def run(self):
        cfg = self.config

        T = cfg.T

        b_current = np.array([cfg.init["b"][f"b_{i}"] for i in range(7)], dtype=float)

        phi_current = np.array(
            [cfg.init["phi"][f"phi_{i}"] for i in range(7)],
            dtype=float,
        )

        gamma_current = cfg.init["gamma"]

        kappa_current = np.array(
            [cfg.init["kappa"][f"kappa_{i}"] for i in range(1, 3)],
            dtype=float,
        )

        rho_current = np.array(
            [self._sample(cfg.noise["rho"][f"rho_{i}"]) for i in range(8)],
            dtype=float,
        )

        delta_kappa = np.array(
            [
                (
                    cfg.jumps["delta_kappa"][f"delta_kappa_{i}"]
                    if 0 in cfg.jumps["times"][f"delta_kappa_{i}"]
                    else 0
                )
                for i in range(1, 3)
            ],
            dtype=float,
        )

        delta_phi = np.array(
            [
                self._sample(cfg.noise["delta_phi"][f"delta_phi_{i}"])
                for i in range(1, 7)
            ],
            dtype=float,
        )

        delta_gamma = self._sample(cfg.noise["delta_gamma"])

        results = [
            (
                0,
                *b_current,
                0,
                *phi_current,
                gamma_current,
                *kappa_current,
                *rho_current,
                *delta_kappa,
                *delta_phi,
                delta_gamma,
            )
        ]

        for t in range(T):
            b_next = np.array(
                [
                    (1 - phi_current[0]) * b_current[0]
                    - gamma_current * b_current[0]
                    + rho_current[0],
                    *[
                        phi_current[i - 1] * b_current[i - 1] + rho_current[i]
                        for i in range(1, 8)
                    ],
                ],
                dtype=float,
            )

            phi_next = np.array(
                [
                    phi_current[0] + kappa_current[0] + delta_phi[0],
                    *[phi_current[i] + delta_phi[i - 1] for i in range(1, 7)],
                ],
                dtype=float,
            )

            gamma_next = gamma_current + kappa_current[1] + delta_gamma

            kappa_next = kappa_current + delta_kappa

            b_current = b_next
            phi_current = phi_next
            gamma_current = gamma_next
            kappa_current = kappa_next
            rho_current = np.array(
                [self._sample(cfg.noise["rho"][f"rho_{i}"]) for i in range(8)],
                dtype=float,
            )
            delta_kappa = np.array(
                [
                    (
                        cfg.jumps["delta_kappa"][f"delta_kappa_{i}"]
                        if t + 1 in cfg.jumps["times"][f"delta_kappa_{i}"]
                        else 0
                    )
                    for i in range(1, 3)
                ],
                dtype=float,
            )
            delta_phi = np.array(
                [
                    self._sample(cfg.noise["delta_phi"][f"delta_phi_{i}"])
                    for i in range(1, 7)
                ],
                dtype=float,
            )
            delta_gamma = self._sample(cfg.noise["delta_gamma"])

            results.append(
                (
                    t + 1,
                    *b_current,
                    *phi_current,
                    gamma_current,
                    *kappa_current,
                    *rho_current,
                    *delta_kappa,
                    *delta_phi,
                    delta_gamma,
                )
            )

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            columns = (
                ["t"]
                + [f"b_{i}" for i in range(8)]
                + [f"phi_{i}" for i in range(7)]
                + ["gamma"]
                + [f"kappa_{i}" for i in range(1, 3)]
                + [f"rho_{i}" for i in range(8)]
                + [f"delta_kappa_{i}" for i in range(1, 3)]
                + [f"delta_phi_{i}" for i in range(1, 7)]
                + ["delta_gamma"]
            )
            writer.writerow(columns)
            writer.writerows(results)

    def _sample(self, params: dict) -> float:
        if params["distribution"] == "normal":
            return self.rng.normal(loc=params["mean"], scale=np.sqrt(params["var"]))
        else:
            return self.rng.uniform(
                low=params["min"],
                high=params["max"],
            )
