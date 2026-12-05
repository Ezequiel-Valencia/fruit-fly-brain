import numpy as np
import pytest

from fruit_fly_brain.brain.reservoir import FlyBrainReservoirHarness


@pytest.fixture(scope="module")
def brain_harness() -> FlyBrainReservoirHarness:
    return FlyBrainReservoirHarness().use_pathway("smell", n_features=8)


def test_simulate(brain_harness: FlyBrainReservoirHarness):
    hist = brain_harness.simulate(np.ones(8), T=30)
    assert hist.shape == (30, brain_harness.N)
    print(brain_harness.response_summary(hist=hist))


def test_smell_pathway_feeds_orns_and_reads_kenyon_cells(brain_harness: FlyBrainReservoirHarness):
    assert set(brain_harness.readout["role"].unique()) == {"KC"}
    input_rows = np.unique(brain_harness.M.tocoo().row)
    assert set(brain_harness.meta[input_rows]["role"].unique()) == {"ORN"}


def test_typed_map_drives_whole_orn_types(brain_harness: FlyBrainReservoirHarness):
    M = brain_harness.M.tocsc()
    for f, types in brain_harness.feature_types.items():
        assert len(set(types)) == 3
        driven = brain_harness.meta[M[:, [f]].tocoo().row]
        expected = brain_harness.select(roles="ORN", cell_type=types)
        assert set(driven["i"].to_list()) == set(expected["i"].to_list())


def test_typed_map_gives_more_distinct_smells_than_random():
    def mean_pattern_corr(h: FlyBrainReservoirHarness) -> float:
        Y = h.output_matrix(np.eye(8))  # each feature ("smell") on its own
        return float(np.corrcoef(Y)[np.triu_indices(8, 1)].mean())

    h = FlyBrainReservoirHarness().use_pathway("smell", n_features=8)
    typed = mean_pattern_corr(h)
    h.build_input_map(h.select(roles="ORN"), n_features=8)
    random = mean_pattern_corr(h)
    print(f"KC pattern correlation between smells: typed={typed:.2f}, random={random:.2f}")
    assert typed < random


def test_output_matrix(brain_harness: FlyBrainReservoirHarness):
    X = np.random.default_rng(0).random((10, 8))
    out = brain_harness.output_matrix(X)
    assert out.shape == (10, brain_harness.readout.height)
    assert out.max() > 0


def test_output_matrix_custom_readout(brain_harness: FlyBrainReservoirHarness):
    pns = brain_harness.select(roles="PN")
    out = brain_harness.output_matrix(np.ones((2, 8)), readout_sel=pns)
    assert out.shape == (2, pns.height)


def test_batching_matches_single_simulation(brain_harness: FlyBrainReservoirHarness):
    X = np.random.default_rng(0).random((5, 8))
    batched = brain_harness.output_matrix(X, batch_size=2)
    kc = brain_harness.indices(brain_harness.readout)
    single = np.stack([brain_harness.simulate(x)[-1, kc] for x in X])
    np.testing.assert_allclose(batched, single, rtol=1e-4, atol=1e-6)


def test_translation_keeps_inputs_distinct(brain_harness: FlyBrainReservoirHarness):
    report = brain_harness.translation_report(np.random.default_rng(0).random((50, 8)))
    print(report)
    assert report["output_rank"] >= report["input_rank"]


def test_wrong_feature_count_raises(brain_harness: FlyBrainReservoirHarness):
    with pytest.raises(ValueError):
        brain_harness.output_matrix(np.ones((2, 3)))


def test_shuffled_brain_keeps_each_neurons_outputs_but_rewires(brain_harness: FlyBrainReservoirHarness):
    real, fake = brain_harness.W, FlyBrainReservoirHarness(shuffle_seed=0).W
    # Each neuron sends the same total (signed) weight; only the global scale differs.
    real_out, fake_out = real.sum(axis=0), fake.sum(axis=0)
    has_out = real_out != 0
    ratio = fake_out[has_out] / real_out[has_out]
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-3)
    # ...but who it connects to has changed.
    assert ((real != 0) != (fake != 0)).nnz > 0
