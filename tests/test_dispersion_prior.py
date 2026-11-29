import numpy as np
import pandas as pd
import pytest
from scipy.special import polygamma
from scipy.stats import chi2
from scipy.stats import norm

from pydeseq2.dds import DeseqDataSet
from pydeseq2.stats import fit_low_df_dispersion_prior
from pydeseq2.stats import mean_absolute_deviation


def residual_fixture(residual_df: int) -> np.ndarray:
    """Return deterministic draws from the documented model with variance 0.75."""
    n_residuals = 2_003
    positions = np.arange(n_residuals)
    chi_probabilities = (positions + 0.5) / n_residuals
    normal_probabilities = ((positions * 887) % n_residuals + 0.5) / n_residuals
    return (
        np.log(chi2.ppf(chi_probabilities, residual_df))
        + np.sqrt(0.75) * norm.ppf(normal_probabilities)
        - np.log(residual_df)
    )


@pytest.mark.parametrize(
    ("residual_df", "expected"),
    [
        (1, 0.7047047047047047),
        (2, 0.6966966966966966),
        (3, 0.7127127127127127),
    ],
)
def test_low_df_prior_is_stable(residual_df, expected):
    """Pin the deterministic Python simulation stream at each supported low df."""
    estimate = fit_low_df_dispersion_prior(residual_fixture(residual_df), residual_df)

    assert estimate == expected


def test_low_df_prior_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="1, 2, or 3"):
        fit_low_df_dispersion_prior(residual_fixture(4), 4)
    with pytest.raises(ValueError, match="no finite log residual"):
        fit_low_df_dispersion_prior(np.array([np.nan, -10.0, 10.0]), 3)


def test_low_df_prior_does_not_mutate_global_rng():
    np.random.seed(42)
    state_before = np.random.get_state()

    first = fit_low_df_dispersion_prior(residual_fixture(3), 3)
    second = fit_low_df_dispersion_prior(residual_fixture(3), 3)
    state_after = np.random.get_state()

    assert first == second
    assert state_before[0] == state_after[0]
    np.testing.assert_array_equal(state_before[1], state_after[1])
    assert state_before[2:] == state_after[2:]


def dataset_with_residual_df(residual_df: int) -> DeseqDataSet:
    residuals = residual_fixture(residual_df)
    n_samples = residual_df + 2
    samples = [f"s{idx}" for idx in range(n_samples)]
    genes = [f"g{idx}" for idx in range(residuals.size)]
    counts = pd.DataFrame(1, index=samples, columns=genes)
    metadata = pd.DataFrame(
        {"condition": ["A"] + ["B"] * (n_samples - 1)},
        index=samples,
    )
    dds = DeseqDataSet(counts=counts, metadata=metadata, design="~condition", quiet=True)
    dds.var["non_zero"] = True
    dds.non_zero_idx = np.arange(dds.n_vars)
    dds.non_zero_genes = dds.var_names
    dds.var["genewise_dispersions"] = np.exp(residuals)
    dds.var["fitted_dispersions"] = 1.0
    return dds


@pytest.mark.parametrize("residual_df", [1, 2, 3])
def test_dataset_uses_low_df_prior(residual_df):
    dds = dataset_with_residual_df(residual_df)

    dds.fit_dispersion_prior()

    expected = fit_low_df_dispersion_prior(residual_fixture(residual_df), residual_df)
    assert dds.uns["prior_disp_var"] == expected


def test_df_four_preserves_the_ordinary_estimator():
    dds = dataset_with_residual_df(4)
    stored_residuals = np.log(dds.var["genewise_dispersions"]) - np.log(dds.var["fitted_dispersions"])
    expected_squared_logres = mean_absolute_deviation(stored_residuals) ** 2
    expected = np.maximum(expected_squared_logres - polygamma(1, 2.0), 0.25)

    dds.fit_dispersion_prior()

    assert dds.uns["_squared_logres"] == expected_squared_logres
    assert dds.uns["prior_disp_var"] == expected
