from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from riid import SeedMixer, StaticSynthesizer, read_hdf
from scipy.ndimage import gaussian_filter1d
from scipy.ndimage import shift as channel_shift

BACKGROUND_LABEL = "__background__"
OOD_LABEL = "__ood__"


@dataclass(frozen=True)
class SpectrumDataset:
    counts: np.ndarray
    labels: np.ndarray
    row_ids: np.ndarray
    live_time_seconds: np.ndarray
    snr: np.ndarray
    condition: np.ndarray

    def __post_init__(self) -> None:
        rows = self.counts.shape[0]
        if self.counts.ndim != 2:
            raise ValueError("counts must be a 2-D array")
        if any(
            len(values) != rows
            for values in (
                self.labels,
                self.row_ids,
                self.live_time_seconds,
                self.snr,
                self.condition,
            )
        ):
            raise ValueError("dataset arrays have inconsistent row counts")
        if not np.all(np.isfinite(self.counts)) or np.any(self.counts < 0):
            raise ValueError("counts must be finite and non-negative")
        if len(set(self.row_ids.tolist())) != rows:
            raise ValueError("row_ids must be unique")

    def subset(self, indices: np.ndarray | list[int]) -> SpectrumDataset:
        idx = np.asarray(indices)
        return SpectrumDataset(
            counts=self.counts[idx],
            labels=self.labels[idx],
            row_ids=self.row_ids[idx],
            live_time_seconds=self.live_time_seconds[idx],
            snr=self.snr[idx],
            condition=self.condition[idx],
        )


@dataclass(frozen=True)
class DatasetBundle:
    train_pool: SpectrumDataset
    validation_known: SpectrumDataset
    validation_background: SpectrumDataset
    test_in_distribution: SpectrumDataset
    test_shifted: SpectrumDataset
    test_background: SpectrumDataset
    test_ood: SpectrumDataset
    isotope_classes: tuple[str, ...]

    def assert_disjoint(self) -> None:
        named = {
            "train": self.train_pool,
            "validation_known": self.validation_known,
            "validation_background": self.validation_background,
            "test_id": self.test_in_distribution,
            "test_shifted": self.test_shifted,
            "test_background": self.test_background,
            "test_ood": self.test_ood,
        }
        for left_name, left in named.items():
            left_ids = set(left.row_ids.tolist())
            for right_name, right in named.items():
                if left_name >= right_name:
                    continue
                overlap = left_ids.intersection(right.row_ids.tolist())
                if overlap:
                    raise ValueError(f"Dataset leakage between {left_name} and {right_name}")


def _seed_for(base_seed: int, role: int) -> int:
    return int(np.random.SeedSequence([base_seed, role]).generate_state(1)[0])


def _load_seeds(raw_dir: Path, isotope_classes: list[str], channels: int):
    foreground = read_hdf(raw_dir / "U-235_th_FALCON_11MIN_fg_seeds.h5")
    background = read_hdf(raw_dir / "U-235_th_FALCON_11MIN_bg_seeds.h5")
    ood = read_hdf(raw_dir / "U-235_th_FALCON_11MIN_ood_seeds.h5")
    labels = foreground.get_labels(target_level="Isotope", max_only=True, level_aggregation="sum")
    missing = set(isotope_classes).difference(labels.tolist())
    if missing:
        raise ValueError(f"Requested isotope seeds are absent: {sorted(missing)}")
    foreground = foreground[labels.isin(isotope_classes)]
    foreground.drop_sources_columns_with_all_zeros()
    for sample_set in (foreground, background, ood):
        sample_set.downsample_spectra(channels)
        sample_set.normalize()
    return foreground, background, ood


def _background_mixture(background_seeds, rng: np.random.Generator):
    return next(
        SeedMixer(
            background_seeds,
            mixture_size=background_seeds.n_samples,
            dirichlet_alpha=2.0,
            rng=rng,
        )(1)
    )


def _synthesize_known(
    *,
    foreground_seeds,
    background_seeds,
    samples_per_class: int,
    live_time: tuple[float, float],
    snr: tuple[float, float],
    bg_cps: float,
    rng: np.random.Generator,
    role: str,
    shifted: bool,
    calibration_drift_fraction: float,
    blur_sigma: float,
) -> SpectrumDataset:
    mixed_background = _background_mixture(background_seeds, rng)
    synthesizer = StaticSynthesizer(
        samples_per_seed=int(samples_per_class),
        live_time_function="uniform",
        live_time_function_args=tuple(float(v) for v in live_time),
        snr_function="log10",
        snr_function_args=tuple(float(v) for v in snr),
        bg_cps=float(bg_cps),
        apply_poisson_noise=True,
        return_fg=False,
        return_gross=True,
        rng=rng,
    )
    _, gross = synthesizer.generate(foreground_seeds, mixed_background, verbose=False)
    counts = gross.spectra.to_numpy(dtype=np.float64)
    if shifted:
        shifted_counts = np.empty_like(counts)
        channel_offset = counts.shape[1] * float(calibration_drift_fraction)
        for index, spectrum in enumerate(counts):
            expected = channel_shift(
                spectrum, shift=channel_offset, order=1, mode="constant", cval=0.0
            )
            expected = gaussian_filter1d(expected, sigma=float(blur_sigma), mode="nearest")
            shifted_counts[index] = rng.poisson(np.clip(expected, 0.0, None))
        counts = shifted_counts
    labels = gross.get_labels(
        target_level="Isotope", max_only=True, level_aggregation="sum"
    ).to_numpy(dtype=str)
    rows = counts.shape[0]
    return SpectrumDataset(
        counts=counts,
        labels=labels,
        row_ids=np.asarray([f"{role}:known:{index:06d}" for index in range(rows)]),
        live_time_seconds=gross.info.live_time.to_numpy(dtype=np.float64),
        snr=gross.info.snr.to_numpy(dtype=np.float64),
        condition=np.asarray([role] * rows),
    )


def _synthesize_background(
    *,
    background_seeds,
    samples: int,
    live_time: tuple[float, float],
    bg_cps: float,
    rng: np.random.Generator,
    role: str,
) -> SpectrumDataset:
    mixture = _background_mixture(background_seeds, rng)
    template = mixture.spectra.iloc[0].to_numpy(dtype=np.float64)
    template = template / template.sum()
    live_times = rng.uniform(live_time[0], live_time[1], size=samples)
    counts = np.vstack(
        [rng.poisson(template * float(bg_cps) * seconds) for seconds in live_times]
    ).astype(np.float64)
    return SpectrumDataset(
        counts=counts,
        labels=np.asarray([BACKGROUND_LABEL] * samples),
        row_ids=np.asarray([f"{role}:background:{index:06d}" for index in range(samples)]),
        live_time_seconds=live_times,
        snr=np.zeros(samples, dtype=np.float64),
        condition=np.asarray([role] * samples),
    )


def _synthesize_ood(
    *,
    ood_seeds,
    background_seeds,
    samples_per_class: int,
    live_time: tuple[float, float],
    snr: tuple[float, float],
    bg_cps: float,
    rng: np.random.Generator,
    role: str,
    calibration_drift_fraction: float,
    blur_sigma: float,
) -> SpectrumDataset:
    known_like = _synthesize_known(
        foreground_seeds=ood_seeds,
        background_seeds=background_seeds,
        samples_per_class=samples_per_class,
        live_time=live_time,
        snr=snr,
        bg_cps=bg_cps,
        rng=rng,
        role=role,
        shifted=True,
        calibration_drift_fraction=calibration_drift_fraction,
        blur_sigma=blur_sigma,
    )
    return SpectrumDataset(
        counts=known_like.counts,
        labels=np.asarray([OOD_LABEL] * len(known_like.labels)),
        row_ids=np.asarray([f"{role}:ood:{index:06d}" for index in range(len(known_like.labels))]),
        live_time_seconds=known_like.live_time_seconds,
        snr=known_like.snr,
        condition=known_like.condition,
    )


def build_dataset_bundle(raw_dir: str | Path, protocol: dict, seed: int) -> DatasetBundle:
    raw_path = Path(raw_dir)
    isotope_classes = [str(value) for value in protocol["isotopes"]]
    foreground, background, ood = _load_seeds(
        raw_path, isotope_classes, int(protocol["target_channels"])
    )
    sample_counts = protocol["samples_per_class"]
    live_time = protocol["live_time_seconds"]
    snr = protocol["snr"]
    bg_cps = protocol["background_cps"]
    drift = float(protocol["calibration_drift_fraction"])
    blur = float(protocol["resolution_blur_sigma_channels"])

    def rng(role: int) -> np.random.Generator:
        return np.random.default_rng(_seed_for(seed, role))

    bundle = DatasetBundle(
        train_pool=_synthesize_known(
            foreground_seeds=foreground,
            background_seeds=background,
            samples_per_class=int(sample_counts["train_pool"]),
            live_time=tuple(live_time["train"]),
            snr=tuple(snr["train"]),
            bg_cps=float(bg_cps["train"]),
            rng=rng(10),
            role=f"seed{seed}:train",
            shifted=False,
            calibration_drift_fraction=drift,
            blur_sigma=blur,
        ),
        validation_known=_synthesize_known(
            foreground_seeds=foreground,
            background_seeds=background,
            samples_per_class=int(sample_counts["validation"]),
            live_time=tuple(live_time["validation"]),
            snr=tuple(snr["validation"]),
            bg_cps=float(bg_cps["validation"]),
            rng=rng(20),
            role=f"seed{seed}:validation",
            shifted=False,
            calibration_drift_fraction=drift,
            blur_sigma=blur,
        ),
        validation_background=_synthesize_background(
            background_seeds=background,
            samples=int(sample_counts["validation"]),
            live_time=tuple(live_time["validation"]),
            bg_cps=float(bg_cps["validation"]),
            rng=rng(21),
            role=f"seed{seed}:validation",
        ),
        test_in_distribution=_synthesize_known(
            foreground_seeds=foreground,
            background_seeds=background,
            samples_per_class=int(sample_counts["test_in_distribution"]),
            live_time=tuple(live_time["test_in_distribution"]),
            snr=tuple(snr["test_in_distribution"]),
            bg_cps=float(bg_cps["test_in_distribution"]),
            rng=rng(30),
            role=f"seed{seed}:test-id",
            shifted=False,
            calibration_drift_fraction=drift,
            blur_sigma=blur,
        ),
        test_shifted=_synthesize_known(
            foreground_seeds=foreground,
            background_seeds=background,
            samples_per_class=int(sample_counts["test_shifted"]),
            live_time=tuple(live_time["test_shifted"]),
            snr=tuple(snr["test_shifted"]),
            bg_cps=float(bg_cps["test_shifted"]),
            rng=rng(40),
            role=f"seed{seed}:test-shifted",
            shifted=True,
            calibration_drift_fraction=drift,
            blur_sigma=blur,
        ),
        test_background=_synthesize_background(
            background_seeds=background,
            samples=int(sample_counts["test_shifted"]),
            live_time=tuple(live_time["test_shifted"]),
            bg_cps=float(bg_cps["test_shifted"]),
            rng=rng(41),
            role=f"seed{seed}:test-shifted",
        ),
        test_ood=_synthesize_ood(
            ood_seeds=ood,
            background_seeds=background,
            samples_per_class=int(sample_counts["test_shifted"]),
            live_time=tuple(live_time["test_shifted"]),
            snr=tuple(snr["test_shifted"]),
            bg_cps=float(bg_cps["test_shifted"]),
            rng=rng(42),
            role=f"seed{seed}:test-shifted",
            calibration_drift_fraction=drift,
            blur_sigma=blur,
        ),
        isotope_classes=tuple(isotope_classes),
    )
    bundle.assert_disjoint()
    return bundle


def limited_training_subset(
    dataset: SpectrumDataset, isotope_classes: tuple[str, ...], per_class: int, seed: int
) -> SpectrumDataset:
    rng = np.random.default_rng(_seed_for(seed, 99 + per_class))
    selected: list[int] = []
    for label in isotope_classes:
        candidates = np.flatnonzero(dataset.labels == label)
        if len(candidates) < per_class:
            raise ValueError(f"Only {len(candidates)} rows available for {label}")
        selected.extend(rng.choice(candidates, size=per_class, replace=False).tolist())
    selected_array = np.asarray(sorted(selected), dtype=int)
    return dataset.subset(selected_array)
