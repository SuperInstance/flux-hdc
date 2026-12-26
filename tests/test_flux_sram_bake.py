"""Tests for the flux_sram_bake "metal bake" pipeline.

The suite covers feature extraction, the semantic hypervector construction, the
64-byte SRAM record layout and the scanning/baking pipeline that turns guard
files into a deployable SRAM image.
"""

import hashlib
import json
import struct

import pytest

import flux_sram_bake as bake


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def test_extract_features_detects_a_range():
    features = bake.extract_features("temp in [0, 100]")
    assert features["is_range"] is True
    assert features["is_domain"] is False
    assert features["is_exact"] is False


def test_extract_features_detects_a_domain():
    features = bake.extract_features("flags in domain 0x3F")
    assert features["is_domain"] is True


def test_extract_features_detects_an_exact_constraint():
    features = bake.extract_features("mode equals 3")
    assert features["is_exact"] is True


def test_extract_features_detects_a_zero_lower_bound():
    features = bake.extract_features("temp in [0, 100]")
    assert features["is_low_zero"] is True


def test_extract_features_detects_a_nonzero_lower_bound():
    features = bake.extract_features("temp in [10, 100]")
    assert features["is_low_zero"] is False


def test_extract_features_classifies_value_widths():
    small = bake.extract_features("count in [0, 50]")
    assert small["is_8bit"] is True
    assert small["is_16bit"] is True
    assert small["is_32bit"] is False
    assert small["magnitude_small"] is True

    medium = bake.extract_features("count in [0, 200]")
    assert medium["is_8bit"] is True
    assert medium["magnitude_small"] is False
    assert medium["magnitude_medium"] is True

    large = bake.extract_features("count in [0, 100000]")
    assert large["is_8bit"] is False
    assert large["is_16bit"] is False
    assert large["is_32bit"] is True
    assert large["magnitude_large"] is True


def test_extract_features_without_numbers_is_safe():
    features = bake.extract_features("no numbers here")
    assert features["is_low_zero"] is False
    assert features["is_8bit"] is True
    assert features["is_32bit"] is False


def test_extract_features_detects_safety_and_performance_words():
    safety = bake.extract_features("critical temperature limit")
    assert safety["is_safety"] is True
    assert safety["is_performance"] is False

    performance = bake.extract_features("throughput must stay high")
    assert performance["is_performance"] is True


def test_extract_features_is_case_insensitive():
    assert bake.extract_features("CRITICAL LIMIT")["is_safety"] is True


# ---------------------------------------------------------------------------
# Semantic hypervectors
# ---------------------------------------------------------------------------

def test_features_to_hypervector_has_the_requested_length():
    features = bake.extract_features("temp in [0, 100]")
    assert len(bake.features_to_hypervector(features)) == 1024
    assert len(bake.features_to_hypervector(features, 256)) == 256


def test_features_to_hypervector_is_deterministic():
    features = bake.extract_features("temp in [0, 100]")
    assert bake.features_to_hypervector(features) == bake.features_to_hypervector(features)


def test_identical_features_produce_identical_vectors():
    a = bake.features_to_hypervector(bake.extract_features("temp in [0, 100]"))
    b = bake.features_to_hypervector(bake.extract_features("other in [0, 100]"))
    assert a == b


def test_different_features_produce_different_vectors():
    a = bake.features_to_hypervector(bake.extract_features("temp in [0, 100]"))
    b = bake.features_to_hypervector(bake.extract_features("speed in [100, 200]"))
    assert a != b


# ---------------------------------------------------------------------------
# SRAM records
# ---------------------------------------------------------------------------

def _features(text="temp in [0, 100]"):
    return bake.extract_features(text)


def test_make_sram_record_is_one_cache_line():
    features = _features()
    hv = bake.features_to_hypervector(features)
    record = bake.make_sram_record(0, "temp", features, hv)
    assert len(record) == bake.CACHE_LINE


def test_make_sram_record_uses_the_sha256_fingerprint():
    features = _features()
    hv = bake.features_to_hypervector(features)
    record = bake.make_sram_record(0, "temp", features, hv)
    expected = int(hashlib.sha256(b"temp").hexdigest()[:16], 16)
    assert struct.unpack("<Q", record[0:8])[0] == expected


def test_make_sram_record_stores_the_concept_id():
    features = _features()
    hv = bake.features_to_hypervector(features)
    record = bake.make_sram_record(7, "temp", features, hv)
    assert struct.unpack("<I", record[24:28])[0] == 7


def test_make_sram_record_sets_the_type_flags():
    features = _features("critical temp in [0, 100]")
    hv = bake.features_to_hypervector(features)
    record = bake.make_sram_record(0, "temp", features, hv)
    flags = struct.unpack("<I", record[32:36])[0]
    assert flags & 1  # is_range
    assert flags & 8  # is_safety
    assert flags & 16  # is_low_zero


def test_make_sram_record_packs_the_feature_mask():
    features = _features()
    hv = bake.features_to_hypervector(features)
    record = bake.make_sram_record(0, "temp", features, hv)
    mask = struct.unpack("<I", record[28:32])[0]
    names = sorted(features)
    for idx, name in enumerate(names[:32]):
        if features[name]:
            assert mask & (1 << idx)
        else:
            assert not mask & (1 << idx)


def test_make_sram_record_pads_the_tail_with_zeros():
    features = _features()
    hv = bake.features_to_hypervector(features)
    record = bake.make_sram_record(0, "temp", features, hv)
    assert record[36:] == bytes(28)


# ---------------------------------------------------------------------------
# Guard file scanning
# ---------------------------------------------------------------------------

def test_scan_guard_files_finds_guard_files(tmp_path):
    (tmp_path / "one.guard").write_text("temp in [0, 100]\n")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "two.guard").write_text("speed in [10, 20]\n")
    (tmp_path / "ignored.txt").write_text("nothing")

    found = bake.scan_guard_files(str(tmp_path))
    assert len(found) == 2
    assert all(path.endswith(".guard") for path in found)


def test_scan_guard_files_on_a_missing_directory_is_empty(tmp_path):
    assert bake.scan_guard_files(str(tmp_path / "missing")) == []


def test_parse_guard_file_parses_ranges(tmp_path):
    guard = tmp_path / "a.guard"
    guard.write_text("temp in [0, 100]\n")
    constraints = bake.parse_guard_file(str(guard))
    assert constraints == [{
        "type": "range",
        "name": "temp",
        "params": {"lo": 0, "hi": 100},
        "text": "temp in [0, 100]",
    }]


def test_parse_guard_file_skips_comments_and_blank_lines(tmp_path):
    guard = tmp_path / "a.guard"
    guard.write_text("# a comment\n\ntemp in [0, 100]\n")
    constraints = bake.parse_guard_file(str(guard))
    assert len(constraints) == 1
    assert constraints[0]["name"] == "temp"


def test_parse_guard_file_accepts_the_constraint_keyword(tmp_path):
    guard = tmp_path / "a.guard"
    guard.write_text("constraint temp in [0, 100]\n")
    constraints = bake.parse_guard_file(str(guard))
    assert constraints[0]["name"] == "temp"


def test_parse_guard_file_parses_hexadecimal_domain_masks(tmp_path):
    guard = tmp_path / "a.guard"
    guard.write_text("flags in domain 0x3F\n")
    constraints = bake.parse_guard_file(str(guard))
    assert constraints[0]["type"] == "domain"
    assert constraints[0]["params"]["mask"] == 0x3F


def test_parse_guard_file_parses_decimal_domain_masks(tmp_path):
    guard = tmp_path / "a.guard"
    guard.write_text("flags in domain 63\n")
    constraints = bake.parse_guard_file(str(guard))
    assert constraints[0]["params"]["mask"] == 63


# ---------------------------------------------------------------------------
# Baking
# ---------------------------------------------------------------------------

def _constraints():
    return [
        {"type": "range", "name": "temp", "params": {"lo": 0, "hi": 100},
         "text": "temp in [0, 100]"},
        {"type": "domain", "name": "flags", "params": {"mask": 0x3F},
         "text": "flags in domain 0x3F"},
    ]


def test_bake_sram_writes_a_header_and_one_record_per_constraint(tmp_path):
    out = tmp_path / "kb.sram"
    assert bake.bake_sram(_constraints(), str(out)) == 2

    data = out.read_bytes()
    magic, version, count = struct.unpack("<4sII", data[:12])
    assert magic == b"FLUX"
    assert version == 1
    assert count == 2
    assert len(data) == 12 + 2 * bake.CACHE_LINE


def test_bake_sram_writes_the_metadata_sidecar(tmp_path):
    out = tmp_path / "kb.sram"
    bake.bake_sram(_constraints(), str(out))
    meta_path = tmp_path / "kb.json"
    assert meta_path.exists()

    metadata = json.loads(meta_path.read_text())
    assert [entry["name"] for entry in metadata] == ["temp", "flags"]
    assert metadata[0]["type"] == "range"
    assert metadata[1]["params"]["mask"] == 0x3F
    assert metadata[0]["features"]["is_range"] is True


def test_bake_sram_of_no_constraints_writes_an_empty_image(tmp_path):
    out = tmp_path / "kb.sram"
    assert bake.bake_sram([], str(out)) == 0
    data = out.read_bytes()
    assert struct.unpack("<4sII", data[:12]) == (b"FLUX", 1, 0)


def test_bake_c_header_declares_the_record_layout(tmp_path):
    out = tmp_path / "kb.h"
    bake.bake_c_header(_constraints(), str(out))
    header = out.read_text()
    assert "#define FLUX_KB_COUNT 2" in header
    assert "typedef struct" in header
    assert "flux_kb_similarity" in header
    assert "static const FluxKBRecord flux_kb[FLUX_KB_COUNT]" in header
    assert "/* temp */" in header


def test_bake_c_header_honours_the_variable_name(tmp_path):
    out = tmp_path / "kb.h"
    bake.bake_c_header(_constraints(), str(out), var_name="other_kb")
    assert "static const FluxKBRecord other_kb[FLUX_KB_COUNT]" in out.read_text()


@pytest.mark.parametrize("dimension", [64, 128, 1024])
def test_features_to_hypervector_supports_other_dimensions(dimension):
    features = _features()
    assert len(bake.features_to_hypervector(features, dim=dimension)) == dimension