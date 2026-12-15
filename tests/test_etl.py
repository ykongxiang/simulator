"""CPU checks complement the one real CUDA/native validation run."""
import importlib.util
from pathlib import Path

import numpy as np

from dyngen_simulator import etl


def test_simultaneous_stoichiometry_and_clipping():
    # Permuted molecule layout; reaction firings all use the old state.
    molecules=np.array([[2,0,3],[1,5,4]])
    x=np.array([[10.,0.,1.,20.,2.,5.]])
    firings=np.array([[[1,4,7,3,2,1],[3,2,6,0,8,9]]])
    result=etl.step_counts(x,firings,molecules)
    np.testing.assert_array_equal(result,[[12,1,0,26,0,0]])
    np.testing.assert_array_equal(x,[[10,0,1,20,2,5]])


def test_distribution_comparison_identical_and_shift():
    x=np.arange(48,dtype=float).reshape(2,4,6)
    molecules=np.array([[0,1,2],[3,4,5]])
    same=etl.distribution_comparison(x,x,molecules)
    assert same['rna_mean_relative_rmse']==0
    assert same['rna_marginal_w1_normalized']==0
    assert abs(same['total_variance_ratio']-1)<1e-12
    shifted=etl.distribution_comparison(x+5,x,molecules)
    assert shifted['rna_mean_relative_rmse']>0
    assert abs(shifted['total_variance_ratio']-1)<1e-12


def test_burn_freezes_molecular_rows_without_disabling_splicing():
    molecules=np.array([[2,0,3],[1,5,4]])
    x=np.array([[10.,0.,1.,20.,2.,5.]])
    firings=np.array([[[1,4,7,3,2,1],[3,2,6,0,8,9]]])
    mask=np.array([1,0,0,0,0,0])
    # Frozen precursor can still produce unfrozen mRNA: mask rows, not reactions.
    actual=etl.step_counts(x,firings,molecules,mask)
    np.testing.assert_array_equal(actual,[[12,0,1,20,2,5]])
    np.testing.assert_array_equal(etl.step_counts(x,firings,molecules,np.ones(6)),
                                  etl.step_counts(x,firings,molecules))


def test_physical_clock_rejected_before_gpu_allocation():
    # No CUDA runtime is needed to reject incompatible grids.
    simulator=etl.ETL.__new__(etl.ETL)
    simulator.cp=None; simulator.meta={'tau':1/120}
    import pytest
    with pytest.raises(ValueError,match='clock'):
        simulator.simulate(np.zeros((1,3)),[-1],[0,.001])
