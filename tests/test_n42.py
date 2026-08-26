from pathlib import Path

import numpy as np
import pytest

from fieldgamma.io.n42 import expand_counted_zeroes, parse_duration_seconds, parse_n42

MINIMAL_N42 = b"""<?xml version="1.0"?>
<RadInstrumentData xmlns="http://physics.nist.gov/N42/2011/N42" n42DocUUID="fixture-1">
  <RadInstrumentDataCreatorName>FieldGamma test</RadInstrumentDataCreatorName>
  <RadInstrumentInformation id="instrument">
    <RadInstrumentManufacturerName>Test</RadInstrumentManufacturerName>
    <RadInstrumentModelName>Replay</RadInstrumentModelName>
  </RadInstrumentInformation>
  <EnergyCalibration id="cal"><CoefficientValues>0 1</CoefficientValues></EnergyCalibration>
  <RadMeasurement id="measurement">
    <MeasurementClassCode>Foreground</MeasurementClassCode>
    <RealTimeDuration>PT4S</RealTimeDuration>
    <Spectrum id="spectrum" energyCalibrationReference="cal">
      <LiveTimeDuration>PT3.5S</LiveTimeDuration>
      <ChannelData compressionCode="CountedZeroes">1 0 3 2</ChannelData>
    </Spectrum>
  </RadMeasurement>
  <DHS:VendorExtension>ignored</DHS:VendorExtension>
</RadInstrumentData>
"""


def test_duration_parser() -> None:
    assert parse_duration_seconds("P1DT2H3M4.5S") == 93784.5
    with pytest.raises(ValueError):
        parse_duration_seconds("3 seconds")


def test_counted_zero_expansion() -> None:
    np.testing.assert_array_equal(expand_counted_zeroes([1, 0, 3, 2]), [1, 0, 0, 0, 2])
    with pytest.raises(ValueError):
        expand_counted_zeroes([0, -1])


def test_parse_n42_with_unbound_vendor_prefix() -> None:
    document = parse_n42(MINIMAL_N42)
    measurement = document.measurements[0]
    assert document.document_uuid == "fixture-1"
    assert measurement.live_time_seconds == 3.5
    assert measurement.total_counts == 3.0
    np.testing.assert_array_equal(measurement.channel_energies_kev, [0, 1, 2, 3, 4, 5])


def test_upstream_fixture_matches_specutils() -> None:
    path = Path("data/raw/Mn56_DetX_Shielded.n42")
    if not path.exists():
        pytest.skip("run scripts/fetch_data.py to enable upstream cross-check")
    import SpecUtils

    ours = parse_n42(path).measurements[0]
    spec_file = SpecUtils.SpecFile()
    spec_file.loadFile(str(path), SpecUtils.ParserType.Auto)
    theirs = spec_file.measurements()[0]
    np.testing.assert_allclose(ours.counts, theirs.gammaCounts(), rtol=0, atol=0)
    np.testing.assert_allclose(
        ours.channel_energies_kev, theirs.channelEnergies(), rtol=0, atol=3e-4
    )
    assert ours.live_time_seconds == theirs.liveTime()
