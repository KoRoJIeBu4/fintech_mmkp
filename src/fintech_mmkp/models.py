from dataclasses import dataclass
from math import isfinite
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    T: int
    init: dict[str, Any]
    noise: dict[str, Any]
    jumps: dict[str, Any]

    @staticmethod
    def _check_keys(
        data: Any,
        expected: set[str],
        name: str,
    ) -> None:
        if not isinstance(data, dict):
            raise TypeError(f"{name}: ожидается словарь")

        missing = expected - data.keys()
        extra = data.keys() - expected

        if missing:
            raise ValueError(f"{name}: отсутствуют поля {', '.join(sorted(missing))}")

        if extra:
            raise ValueError(f"{name}: неизвестные поля {', '.join(sorted(extra))}")

    @staticmethod
    def _check_number(
        value: Any,
        name: str,
        min_value: float | None = None,
        max_value: float | None = None,
    ) -> None:
        if type(value) not in (int, float) or not isfinite(value):
            raise ValueError(f"{name}: должно быть конечное число")

        if min_value is not None and value < min_value:
            raise ValueError(f"{name}: значение не может быть меньше {min_value}")

        if max_value is not None and value > max_value:
            raise ValueError(f"{name}: значение не может быть больше {max_value}")

    @classmethod
    def _check_distribution(
        cls,
        params: Any,
        name: str,
    ) -> None:
        if not isinstance(params, dict):
            raise TypeError(f"{name}: ожидается словарь")

        distribution = params.get("distribution")

        if distribution == "normal":
            cls._check_keys(
                params,
                {"distribution", "mean", "var"},
                name,
            )

            cls._check_number(params["mean"], f"{name}.mean")
            cls._check_number(
                params["var"],
                f"{name}.var",
                min_value=0,
            )

        elif distribution == "uniform":
            cls._check_keys(
                params,
                {"distribution", "min", "max"},
                name,
            )

            cls._check_number(params["min"], f"{name}.min")
            cls._check_number(params["max"], f"{name}.max")

            if params["min"] > params["max"]:
                raise ValueError(f"{name}: min не может быть больше max")

        else:
            raise ValueError(f"{name}: распределение должно быть normal или uniform")

    @classmethod
    def from_dict(cls, data: Any) -> "ModelConfig":
        cls._check_keys(
            data,
            {"T", "init", "noise", "jumps"},
            "Конфигурация",
        )
        return cls(**data)

    def __post_init__(self) -> None:
        if type(self.T) is not int or self.T <= 0:
            raise ValueError("T: должно быть положительное целое число")

        self._check_keys(
            self.init,
            {"b", "phi", "gamma", "kappa"},
            "init",
        )

        groups = (
            ("b", range(7), 0, None),
            ("phi", range(7), 0, 1),
            ("kappa", range(1, 3), None, None),
        )

        for group, indices, min_val, max_val in groups:
            values = self.init[group]
            expected = {f"{group}_{i}" for i in indices}

            self._check_keys(values, expected, f"init.{group}")

            for key, value in values.items():
                self._check_number(
                    value,
                    f"init.{group}.{key}",
                    min_val,
                    max_val,
                )

        self._check_number(
            self.init["gamma"],
            "init.gamma",
            min_value=0,
            max_value=1,
        )

        if self.init["phi"]["phi_0"] + self.init["gamma"] > 1:
            raise ValueError("init: сумма phi_0 и gamma не может быть больше 1")

        self._check_keys(
            self.noise,
            {"rho", "delta_phi", "delta_gamma"},
            "noise",
        )

        noise_groups = (
            ("rho", range(8)),
            ("delta_phi", range(1, 7)),
        )

        for group, indices in noise_groups:
            values = self.noise[group]
            expected = {f"{group}_{i}" for i in indices}

            self._check_keys(values, expected, f"noise.{group}")

            for key, params in values.items():
                self._check_distribution(
                    params,
                    f"noise.{group}.{key}",
                )

        self._check_distribution(
            self.noise["delta_gamma"],
            "noise.delta_gamma",
        )

        self._check_keys(
            self.jumps,
            {"times", "delta_kappa"},
            "jumps",
        )

        times = self.jumps["times"]

        self._check_keys(
            times,
            {"delta_kappa_1", "delta_kappa_2"},
            "jumps.times",
        )

        for key, moments in times.items():
            if not isinstance(moments, list) or len(moments) != 2:
                raise ValueError(
                    f"jumps.times.{key}: необходимо указать два момента времени"
                )

            for t in moments:
                if type(t) is not int or not 0 <= t < self.T:
                    raise ValueError(
                        f"jumps.times.{key}: моменты должны быть целыми "
                        f"числами от 0 до {self.T - 1}"
                    )

            if moments[0] == moments[1]:
                raise ValueError(
                    f"jumps.times.{key}: моменты скачков должны различаться"
                )

        delta_kappa = self.jumps["delta_kappa"]

        self._check_keys(
            delta_kappa,
            {"delta_kappa_1", "delta_kappa_2"},
            "jumps.delta_kappa",
        )

        for key, value in delta_kappa.items():
            self._check_number(
                value,
                f"jumps.delta_kappa.{key}",
            )
