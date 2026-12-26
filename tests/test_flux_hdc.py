"""Tests for the flux_hdc hyperdimensional constraint matching module.

The suite covers the public API of ``flux_hdc``: hypervector generation, the
HDC operations, the multi-scale semantic constraint encoding, bit folding and
the TUTOR-style matcher including its SRAM/Verilog exports.
"""

import hashlib
import json
import math
import os

import pytest

import flux_hdc as f


# ---------------------------------------------------------------------------
# Hypervector generation
# ---------------------------------------------------------------------------

def test_seed_from_text_is_deterministic():
    assert f.seed_from_text("hello") == f.seed_from_text("hello")


def test_seed_from_text_differs_between_texts():
    assert f.seed_from_text("hello") != f.seed_from_text("world")


def test_generate_hypervector_has_expected_length():
    assert len(f.generate_hypervector(123)) == f.D
    assert len(f.generate_hypervector(123, 64)) == 64


def test_generate_hypervector_is_reproducible():
    assert f.generate_hypervector(7) == f.generate_hypervector(7)
    assert f.generate_hypervector(7) != f.generate_hypervector(8)


def test_generate_hypervector_is_balanced():
    density = sum(f.generate_hypervector(99)) / f.D
    assert 0.4 < density < 0.6


def test_generate_bipolar_hypervector_values():
    hv = f.generate_bipolar_hypervector(5)
    assert len(hv) == f.D
    assert set(hv) <= {-1, 1}


# ---------------------------------------------------------------------------
# HDC operations
# ---------------------------------------------------------------------------

def test_xor_bind_is_self_inverse():
    a = f.generate_hypervector(1)
    b = f.generate_hypervector(2)
    assert f.xor_bind(f.xor_bind(a, b), b) == a


def test_xor_bind_is_commutative():
    a = f.generate_hypervector(3)
    b = f.generate_hypervector(4)
    assert f.xor_bind(a, b) == f.xor_bind(b, a)


def test_xor_bind_rejects_length_mismatch():
    with pytest.raises(ValueError):
        f.xor_bind([0, 1], [0, 1, 0])


def test_majority_bundle_of_empty_input_is_none():
    assert f.majority_bundle([]) is None


def test_majority_bundle_of_single_vector_copies_it():
    hv = f.generate_hypervector(11)
    assert f.majority_bundle([hv]) == hv


def test_majority_bundle_resolves_ties_to_zero():
    ones = [1] * f.D
    zeros = [0] * f.D
    assert f.majority_bundle([ones, zeros]) == zeros


def test_majority_bundle_takes_the_majority():
    ones = [1] * f.D
    zeros = [0] * f.D
    assert f.majority_bundle([ones, ones, zeros]) == ones


def test_bipolar_bundle_of_empty_input_is_none():
    assert f.bipolar_bundle([]) is None


def test_bipolar_bundle_sums_values():
    # Sums are [2, 0, 0, -2]; a non-positive sum becomes -1.
    a = [1, 1, -1, -1]
    b = [1, -1, 1, -1]
    assert f.bipolar_bundle([a, b]) == [1, -1, -1, -1]


def test_bipolar_bundle_resolves_ties_to_negative():
    a = [1, -1]
    b = [-1, 1]
    assert f.bipolar_bundle([a, b]) == [-1, -1]


def test_permute_rotates_the_vector():
    # permute shifts the vector left by `shift` positions.
    v = [0, 1, 0, 0]
    assert f.permute(v, 1) == [1, 0, 0, 0]
    assert f.permute(v, 3) == [0, 0, 1, 0]


def test_permute_by_full_length_is_the_identity():
    v = [1, 0, 1, 0]
    assert f.permute(v, len(v)) == v


def test_hamming_distance_counts_differing_bits():
    assert f.hamming_distance([1, 0, 1], [1, 0, 1]) == 0
    assert f.hamming_distance([1, 0, 1], [1, 1, 1]) == 1


def test_hamming_similarity_is_one_for_identical_vectors():
    v = f.generate_hypervector(21)
    assert f.hamming_similarity(v, v) == 1.0


def test_hamming_similarity_is_zero_for_complements():
    v = f.generate_hypervector(22)
    assert f.hamming_similarity(v, [1 - bit for bit in v]) == 0.0


def test_hamming_distance_rejects_length_mismatch():
    with pytest.raises(ValueError):
        f.hamming_distance([1, 0], [1, 0, 0])


def test_hamming_similarity_rejects_empty_vector():
    with pytest.raises(ValueError):
        f.hamming_similarity([], [])


# ---------------------------------------------------------------------------
# Semantic constraint encoding
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ctype,kwargs", [
    ("range", {"lo": 0, "hi": 100}),
    ("domain", {"mask": 0b1010}),
    ("exact", {"lo": 42}),
])
def test_constraint_to_hypervector_has_expected_length(ctype, kwargs):
    hv = f.constraint_to_hypervector(ctype, **kwargs)
    assert len(hv) == f.D
    assert set(hv) <= {0, 1}


def test_constraint_to_hypervector_rejects_unknown_type():
    with pytest.raises(ValueError):
        f.constraint_to_hypervector("bogus", lo=1, hi=2)


def test_range_constraint_uses_defaults_for_missing_bounds():
    explicit = f.constraint_to_hypervector("range", lo=0, hi=f.MAX_VALUE)
    assert f.constraint_to_hypervector("range") == explicit
    assert f.constraint_to_hypervector("range", lo=0, hi=None) == explicit


def test_encoding_is_deterministic_across_calls():
    a = f.constraint_to_hypervector("range", lo=10, hi=20)
    b = f.constraint_to_hypervector("range", lo=10, hi=20)
    assert a == b


def test_nearly_identical_ranges_are_highly_similar():
    a = f.constraint_to_hypervector("range", lo=0, hi=100)
    b = f.constraint_to_hypervector("range", lo=0, hi=99)
    assert f.hamming_similarity(a, b) > 0.9


def test_large_nearly_identical_ranges_are_highly_similar():
    a = f.constraint_to_hypervector("range", lo=0, hi=45000)
    b = f.constraint_to_hypervector("range", lo=0, hi=44000)
    assert f.hamming_similarity(a, b) > 0.9


def test_disjoint_ranges_are_less_similar_than_overlapping_ones():
    base = f.constraint_to_hypervector("range", lo=0, hi=100)
    near = f.constraint_to_hypervector("range", lo=0, hi=99)
    far = f.constraint_to_hypervector("range", lo=1000, hi=50000)
    assert f.hamming_similarity(base, near) > f.hamming_similarity(base, far)


def test_identical_ranges_have_similarity_one():
    a = f.constraint_to_hypervector("range", lo=5, hi=55)
    b = f.constraint_to_hypervector("range", lo=5, hi=55)
    assert f.hamming_similarity(a, b) == 1.0


def test_different_constraint_types_are_less_similar_than_identical_ones():
    same = f.constraint_to_hypervector("range", lo=0, hi=100)
    other_type = f.constraint_to_hypervector("domain", mask=100)
    exact = f.constraint_to_hypervector("exact", lo=50)
    assert f.hamming_similarity(same, other_type) < 1.0
    assert f.hamming_similarity(same, exact) < 1.0
    assert f.hamming_similarity(other_type, exact) < 1.0


def test_exact_constraints_distinguish_values():
    a = f.constraint_to_hypervector("exact", lo=50)
    b = f.constraint_to_hypervector("exact", lo=51)
    assert f.hamming_similarity(a, b) < 1.0


def test_domain_constraints_distinguish_masks():
    a = f.constraint_to_hypervector("domain", mask=0b1010)
    b = f.constraint_to_hypervector("domain", mask=0b0101)
    assert f.hamming_similarity(a, b) < 1.0


# ---------------------------------------------------------------------------
# Folding and packing
# ---------------------------------------------------------------------------

def test_fold_vector_reduces_to_the_target_size():
    v = f.constraint_to_hypervector("range", lo=0, hi=100)
    assert len(f.fold_vector(v, 128)) == 128


def test_fold_vector_pads_to_the_requested_size():
    v = f.constraint_to_hypervector("range", lo=0, hi=100)
    folded = f.fold_vector(v, 100)
    assert len(folded) == 100
    assert folded[-1] == 0


def test_fold_vector_xors_the_halves():
    v = [1, 0, 0, 1]
    assert f.fold_vector(v, 2) == [1, 1]


def test_pack_to_uint64_packs_big_endian_within_a_word():
    # The first bit of a chunk ends up in the most significant bit of the word.
    assert f.pack_to_uint64([1, 0, 0, 0]) == [0x8000_0000_0000_0000]


def test_pack_to_uint64_pads_short_chunks():
    assert f.pack_to_uint64([1]) == [0x8000_0000_0000_0000]


def test_pack_unpack_round_trip():
    v = f.constraint_to_hypervector("range", lo=3, hi=30)[:128]
    packed = f.pack_to_uint64(v)
    assert f.unpack_from_uint64(packed, 128) == v


def test_unpack_from_uint64_truncates_to_the_requested_length():
    packed = f.pack_to_uint64([1, 1, 1, 1])
    assert len(f.unpack_from_uint64(packed, 2)) == 2


# ---------------------------------------------------------------------------
# Matcher
# ---------------------------------------------------------------------------

def _matcher_with_one_range():
    matcher = f.TUTORConstraintMatcher(f.D)
    matcher.add_range_constraint("temp_safe", 0, 100)
    return matcher


def test_matcher_stores_constraints_and_metadata():
    matcher = f.TUTORConstraintMatcher(f.D)
    matcher.add_range_constraint("temp_safe", 0, 100)
    assert "temp_safe" in matcher.knowledge_base
    assert matcher.constraint_meta["temp_safe"] == ("range", {"lo": 0, "hi": 100})
    assert len(matcher.knowledge_base["temp_safe"]) == f.D


def test_matcher_add_concept_is_deterministic():
    matcher = f.TUTORConstraintMatcher(f.D)
    first = matcher.add_concept("alpha", "alpha text")
    second = matcher.add_concept("beta", "alpha text")
    assert first == second


def test_matcher_query_finds_the_stored_constraint():
    matcher = _matcher_with_one_range()
    query = f.constraint_to_hypervector("range", lo=0, hi=100)
    best, similarity, scores = matcher.query(query)
    assert best == "temp_safe"
    assert similarity == 1.0
    assert scores["temp_safe"] == 1.0


def test_matcher_query_returns_none_below_the_threshold():
    matcher = _matcher_with_one_range()
    query = f.constraint_to_hypervector("range", lo=0, hi=100)
    best, similarity, scores = matcher.query(query, threshold=1.01)
    assert best is None
    assert similarity < 1.01
    assert "temp_safe" in scores


def test_matcher_query_on_empty_knowledge_base():
    matcher = f.TUTORConstraintMatcher(f.D)
    best, similarity, scores = matcher.query(f.generate_hypervector(1))
    assert best is None
    assert similarity == 0
    assert scores == {}


def test_matcher_query_range_uses_range_encoding():
    matcher = _matcher_with_one_range()
    best, similarity, _ = matcher.query_range(0, 100)
    assert best == "temp_safe"
    assert similarity == pytest.approx(1.0)


def test_matcher_bundle_all_of_empty_knowledge_base_is_none():
    assert f.TUTORConstraintMatcher(f.D).bundle_all() is None


def test_matcher_bundle_all_mixes_the_concepts():
    matcher = f.TUTORConstraintMatcher(f.D)
    matcher.add_range_constraint("a", 0, 100)
    matcher.add_range_constraint("b", 200, 300)
    bundled = matcher.bundle_all()
    assert len(bundled) == f.D


def test_matcher_export_sram_writes_one_cache_line_per_concept(tmp_path):
    matcher = f.TUTORConstraintMatcher(f.D)
    matcher.add_range_constraint("a", 0, 100)
    matcher.add_domain_constraint("b", 0b1010)
    out = tmp_path / "kb.sram"
    assert matcher.export_sram(str(out)) == 2
    assert out.stat().st_size == 2 * 64


def test_matcher_export_sram_records_are_cache_line_aligned(tmp_path):
    matcher = f.TUTORConstraintMatcher(f.D)
    matcher.add_range_constraint("a", 0, 100)
    out = tmp_path / "kb.sram"
    matcher.export_sram(str(out))
    data = out.read_bytes()
    for offset in range(0, len(data), 64):
        record = data[offset:offset + 64]
        assert len(record) == 64
        fingerprint = int.from_bytes(record[0:8], "little")
        assert fingerprint == f.seed_from_text("a") & 0xFFFFFFFFFFFFFFFF


def test_matcher_to_c_header_declares_the_knowledge_base():
    matcher = f.TUTORConstraintMatcher(f.D)
    matcher.add_range_constraint("a", 0, 100)
    matcher.add_domain_constraint("b", 0b1010)
    header = matcher.to_c_header()
    assert "#define HDC_DIM 1024" in header
    assert "#define HDC_NUM_CONCEPTS 2" in header
    assert "static const HdcRecord flux_hdc_kb[HDC_NUM_CONCEPTS]" in header
    assert "hdc_similarity" in header


def test_matcher_to_c_header_honours_the_variable_name():
    matcher = f.TUTORConstraintMatcher(f.D)
    matcher.add_range_constraint("a", 0, 100)
    assert "flux_other[HDC_NUM_CONCEPTS]" in matcher.to_c_header("flux_other")


def test_matcher_export_for_verilog_writes_folded_words(tmp_path):
    matcher = f.TUTORConstraintMatcher(f.D)
    matcher.add_range_constraint("a", 0, 100)
    out = tmp_path / "kb.vhex"
    matcher.export_for_verilog(str(out))
    text = out.read_text()
    assert "64'h" in text
    assert text.count("64'h") == 2  # 128 bits -> two 64-bit words
    assert "// a" in text


# ---------------------------------------------------------------------------
# SRAM baking pipeline
# ---------------------------------------------------------------------------

def test_bake_sram_from_kb_without_a_knowledge_base_returns_zero(tmp_path, capsys):
    assert f.bake_sram_from_kb(str(tmp_path)) == 0
    assert "No knowledge base" in capsys.readouterr().out


def test_bake_sram_from_kb_writes_the_artifacts(tmp_path, capsys):
    kb = [
        {"name": "temp", "type": "range", "params": {"lo": 0, "hi": 100}},
        {"name": "flags", "type": "domain", "params": {"mask": 63}},
        {"name": "exact", "type": "exact", "params": {"lo": 7}},
    ]
    (tmp_path / "flux_kb.json").write_text(json.dumps(kb))

    assert f.bake_sram_from_kb(str(tmp_path)) == 3
    assert (tmp_path / "flux_kb.sram").exists()
    assert (tmp_path / "flux_kb.h").exists()
    assert (tmp_path / "flux_kb.vhex").exists()
    assert "Baked 3 concepts" in capsys.readouterr().out


def test_bake_sram_from_kb_honours_an_explicit_output_path(tmp_path):
    kb = [{"name": "temp", "type": "range", "params": {"lo": 0, "hi": 100}}]
    (tmp_path / "flux_kb.json").write_text(json.dumps(kb))
    out = tmp_path / "custom.sram"
    assert f.bake_sram_from_kb(str(tmp_path), str(out)) == 1
    assert out.exists()


def test_validate_semantic_encoding_runs_without_error(capsys):
    f.validate_semantic_encoding()
    out = capsys.readouterr().out
    assert "SEMANTIC ENCODING VALIDATION" in out
    assert "Cross-Type Discrimination" in out


def test_fingerprint_of_a_name_is_derived_from_its_hash():
    name = "temp_safe"
    expected = f.seed_from_text(name) & 0xFFFFFFFFFFFFFFFF
    assert expected == int(hashlib.sha256(name.encode()).hexdigest(), 16) & 0xFFFFFFFFFFFFFFFF
    matcher = f.TUTORConstraintMatcher(f.D)
    matcher.add_range_constraint(name, 0, 100)
    header = matcher.to_c_header()
    assert f"0x{expected:016X}ULL" in header


def test_module_exposes_the_documented_constants():
    assert f.D == 1024
    assert f.MAX_VALUE == 65536
    assert f.NUM_LEVELS == 256
    assert math.isclose(f.LN_MAX, math.log(f.MAX_VALUE))