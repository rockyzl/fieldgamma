from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.interpolate import CubicSpline

MAX_CHANNELS = 131_072
_DURATION = re.compile(
    r"^P(?:(?P<days>[0-9.]+)D)?(?:T(?:(?P<hours>[0-9.]+)H)?"
    r"(?:(?P<minutes>[0-9.]+)M)?(?:(?P<seconds>[0-9.]+)S)?)?$"
)


@dataclass(frozen=True)
class N42Measurement:
    measurement_id: str
    spectrum_id: str
    detector_reference: str | None
    measurement_class: str | None
    live_time_seconds: float
    real_time_seconds: float | None
    counts: np.ndarray
    energy_coefficients: tuple[float, ...]
    energy_deviation_pairs: tuple[tuple[float, float], ...]
    channel_energies_kev: np.ndarray
    remarks: tuple[str, ...]

    @property
    def total_counts(self) -> float:
        return float(self.counts.sum())


@dataclass(frozen=True)
class N42Document:
    document_uuid: str | None
    creator: str | None
    instrument_manufacturer: str | None
    instrument_model: str | None
    measurements: tuple[N42Measurement, ...]


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _children(node: ET.Element, name: str) -> list[ET.Element]:
    return [child for child in node.iter() if _local(child.tag) == name]


def _first_text(node: ET.Element, name: str) -> str | None:
    values = _children(node, name)
    if not values or values[0].text is None:
        return None
    return values[0].text.strip()


def parse_duration_seconds(value: str | None) -> float | None:
    if value is None:
        return None
    match = _DURATION.fullmatch(value.strip())
    if not match:
        raise ValueError(f"Unsupported ISO-8601 duration: {value}")
    parts = {key: float(raw or 0.0) for key, raw in match.groupdict().items()}
    return parts["days"] * 86400 + parts["hours"] * 3600 + parts["minutes"] * 60 + parts["seconds"]


def expand_counted_zeroes(values: list[float]) -> np.ndarray:
    expanded: list[float] = []
    index = 0
    while index < len(values):
        value = values[index]
        if value != 0.0 or index + 1 == len(values) or values[index + 1] == 0.0:
            expanded.append(value)
            index += 1
            continue
        run = values[index + 1]
        if not math.isfinite(run) or run <= 0.5 or run > 65537:
            raise ValueError(f"Invalid CountedZeroes run length: {run}")
        run_length = math.floor(run + 0.5)
        if len(expanded) + run_length > MAX_CHANNELS:
            raise ValueError("Expanded channel count exceeds safety limit")
        expanded.extend([0.0] * run_length)
        index += 2
    return np.asarray(expanded, dtype=np.float64)


def _parse_channel_data(node: ET.Element) -> np.ndarray:
    text = " ".join(node.itertext()).strip()
    if not text:
        raise ValueError("ChannelData is empty")
    values = [float(token) for token in re.split(r"[\s,]+", text) if token]
    compression = (
        node.attrib.get("compressionCode") or node.attrib.get("Compression") or ""
    ).lower()
    counts = expand_counted_zeroes(values) if "counted" in compression else np.asarray(values)
    if counts.size == 0 or counts.size > MAX_CHANNELS:
        raise ValueError(f"Invalid channel count: {counts.size}")
    if not np.all(np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError("Channel counts must be finite and non-negative")
    return counts.astype(np.float64, copy=False)


def _energy_axis(
    coefficients: tuple[float, ...],
    channels: int,
    deviation_pairs: tuple[tuple[float, float], ...] = (),
) -> np.ndarray:
    # N42/SpecUtils expose channel-edge energies: N counts have N+1 edges.
    channel = np.arange(channels + 1, dtype=np.float64)
    energies = np.zeros(channels + 1, dtype=np.float64)
    for order, coefficient in enumerate(coefficients):
        energies += coefficient * np.power(channel, order)
    if deviation_pairs:
        reference_energy = np.asarray([pair[0] for pair in deviation_pairs], dtype=np.float64)
        deviations = np.asarray([pair[1] for pair in deviation_pairs], dtype=np.float64)
        # SpecUtils constructs the forward spline on (energy - deviation,
        # deviation), with zero second derivative on the left, zero first
        # derivative on the right, and constant endpoint extrapolation.
        spline_x = reference_energy - deviations
        spline = CubicSpline(spline_x, deviations, bc_type=((2, 0.0), (1, 0.0)), extrapolate=False)
        correction = spline(energies)
        correction = np.where(energies < spline_x[0], deviations[0], correction)
        correction = np.where(energies > spline_x[-1], deviations[-1], correction)
        energies += correction
    if not np.all(np.isfinite(energies)) or np.any(np.diff(energies) <= 0):
        raise ValueError("Energy calibration must produce a finite, increasing axis")
    return energies


def parse_n42(path_or_bytes: str | Path | bytes) -> N42Document:
    payload = (
        path_or_bytes if isinstance(path_or_bytes, bytes) else Path(path_or_bytes).read_bytes()
    )
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as exc:
        if "unbound prefix" not in str(exc):
            raise ValueError(f"Invalid N42 XML: {exc}") from exc
        # Some real-world/vendor N42 files contain extension tags whose prefix
        # declaration was dropped during serialization. SpecUtils accepts this
        # family of files. Strip element-name prefixes only as a compatibility
        # fallback; standard N42 content remains namespace-addressed by local name.
        sanitized = re.sub(rb"(<\/?)[A-Za-z_][A-Za-z0-9_.-]*:", rb"\1", payload)
        try:
            root = ET.fromstring(sanitized)
        except ET.ParseError as fallback_exc:
            raise ValueError(f"Invalid N42 XML: {fallback_exc}") from fallback_exc

    calibrations: dict[str, tuple[tuple[float, ...], tuple[tuple[float, float], ...]]] = {}
    for calibration in _children(root, "EnergyCalibration"):
        calibration_id = calibration.attrib.get("id")
        coefficient_text = _first_text(calibration, "CoefficientValues")
        if calibration_id and coefficient_text:
            coefficients = tuple(float(value) for value in coefficient_text.split())
            if len(coefficients) < 2:
                raise ValueError(
                    f"Energy calibration {calibration_id} has fewer than two coefficients"
                )
            energy_text = _first_text(calibration, "EnergyValues")
            deviation_text = _first_text(calibration, "EnergyDeviationValues")
            deviation_pairs: tuple[tuple[float, float], ...] = ()
            if energy_text and deviation_text:
                reference = [float(value) for value in energy_text.split()]
                deviations = [float(value) for value in deviation_text.split()]
                if len(reference) != len(deviations) or len(reference) < 2:
                    raise ValueError(f"Invalid deviation pairs for calibration {calibration_id}")
                deviation_pairs = tuple(zip(reference, deviations, strict=True))
            calibrations[calibration_id] = (coefficients, deviation_pairs)

    measurements: list[N42Measurement] = []
    for measurement in _children(root, "RadMeasurement"):
        measurement_id = measurement.attrib.get("id", "unknown")
        measurement_class = _first_text(measurement, "MeasurementClassCode")
        real_time = parse_duration_seconds(_first_text(measurement, "RealTimeDuration"))
        for spectrum in [node for node in measurement if _local(node.tag) == "Spectrum"]:
            channel_nodes = [node for node in spectrum if _local(node.tag) == "ChannelData"]
            if len(channel_nodes) != 1:
                raise ValueError(
                    f"Spectrum {spectrum.attrib.get('id')} must contain one ChannelData"
                )
            counts = _parse_channel_data(channel_nodes[0])
            live_time = parse_duration_seconds(_first_text(spectrum, "LiveTimeDuration"))
            if live_time is None or live_time <= 0:
                raise ValueError("Spectrum live time must be positive")
            calibration_reference = spectrum.attrib.get("energyCalibrationReference")
            calibration = calibrations.get(calibration_reference or "")
            if calibration is None:
                raise ValueError(f"Missing energy calibration: {calibration_reference}")
            coefficients, deviation_pairs = calibration
            remarks = tuple(
                text
                for node in [measurement, spectrum]
                for text in [_first_text(node, "Remark")]
                if text
            )
            measurements.append(
                N42Measurement(
                    measurement_id=measurement_id,
                    spectrum_id=spectrum.attrib.get("id", "unknown"),
                    detector_reference=spectrum.attrib.get("radDetectorInformationReference"),
                    measurement_class=measurement_class,
                    live_time_seconds=live_time,
                    real_time_seconds=real_time,
                    counts=counts,
                    energy_coefficients=coefficients,
                    energy_deviation_pairs=deviation_pairs,
                    channel_energies_kev=_energy_axis(coefficients, counts.size, deviation_pairs),
                    remarks=remarks,
                )
            )
    if not measurements:
        raise ValueError("No gamma spectra were found in N42 document")
    return N42Document(
        document_uuid=root.attrib.get("n42DocUUID"),
        creator=_first_text(root, "RadInstrumentDataCreatorName"),
        instrument_manufacturer=_first_text(root, "RadInstrumentManufacturerName"),
        instrument_model=_first_text(root, "RadInstrumentModelName"),
        measurements=tuple(measurements),
    )
