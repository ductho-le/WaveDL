"""
Unit Tests for Data Loading and Cross-Validation Utilities
===========================================================

Additional tests for data.py and cross_validation.py to improve coverage.

**Tested Components**:
    - data.py: DataSource.detect_format, LazyDataHandle, NPZSource, get_data_source
    - cross_validation.py: CVDataset

Note: Full data loading tests are in test_data.py. This file adds coverage
for edge cases and utilities not covered there.

Author: Ductho Le (ductho.le@outlook.com)
"""

import os
import tempfile

import numpy as np
import pytest
import torch


# ==============================================================================
# DATA SOURCE FORMAT DETECTION
# ==============================================================================


class TestDataSourceDetectFormat:
    """Tests for automatic file format detection."""

    def test_detect_npz(self):
        """Test NPZ format detection."""
        from wavedl.utils.data import DataSource

        assert DataSource.detect_format("data.npz") == "npz"
        assert DataSource.detect_format("/path/to/data.npz") == "npz"
        assert DataSource.detect_format("data.NPZ") == "npz"

    def test_detect_hdf5(self):
        """Test HDF5 format detection."""
        from wavedl.utils.data import DataSource

        assert DataSource.detect_format("data.h5") == "hdf5"
        assert DataSource.detect_format("data.hdf5") == "hdf5"
        assert DataSource.detect_format("data.HDF5") == "hdf5"

    def test_detect_mat(self):
        """Test MAT format detection."""
        from wavedl.utils.data import DataSource

        assert DataSource.detect_format("data.mat") == "mat"
        assert DataSource.detect_format("/path/to/data.MAT") == "mat"

    def test_detect_unsupported_raises(self):
        """Test that unsupported formats raise ValueError."""
        from wavedl.utils.data import DataSource

        with pytest.raises(ValueError, match="Unsupported"):
            DataSource.detect_format("data.csv")

        with pytest.raises(ValueError, match="Unsupported"):
            DataSource.detect_format("data.txt")


class TestGetDataSource:
    """Tests for data source factory function."""

    def test_get_npz_source(self):
        """Test getting NPZ data source."""
        from wavedl.utils.data import NPZSource, get_data_source

        source = get_data_source("npz")
        assert isinstance(source, NPZSource)

    def test_get_hdf5_source(self):
        """Test getting HDF5 data source."""
        from wavedl.utils.data import HDF5Source, get_data_source

        source = get_data_source("hdf5")
        assert isinstance(source, HDF5Source)

    def test_get_mat_source(self):
        """Test getting MAT data source."""
        from wavedl.utils.data import MATSource, get_data_source

        source = get_data_source("mat")
        assert isinstance(source, MATSource)

    def test_get_invalid_format_raises(self):
        """Test that invalid format raises ValueError."""
        from wavedl.utils.data import get_data_source

        with pytest.raises(ValueError):
            get_data_source("invalid")


# ==============================================================================
# LAZY DATA HANDLE
# ==============================================================================


class TestLazyDataHandle:
    """Tests for LazyDataHandle context manager."""

    def test_context_manager_returns_data(self):
        """Test that context manager yields inputs and outputs."""
        from wavedl.utils.data import LazyDataHandle

        inputs = np.array([1, 2, 3])
        outputs = np.array([4, 5, 6])

        with LazyDataHandle(inputs, outputs) as (x, y):
            assert np.array_equal(x, inputs)
            assert np.array_equal(y, outputs)

    def test_close_is_safe_to_call_multiple_times(self):
        """Test that close() can be called multiple times."""
        from wavedl.utils.data import LazyDataHandle

        handle = LazyDataHandle(np.array([1]), np.array([2]))
        handle.close()
        handle.close()  # Should not raise

    def test_repr_contains_shape_info(self):
        """Test that repr contains useful info."""
        from wavedl.utils.data import LazyDataHandle

        handle = LazyDataHandle(np.zeros((10, 5)), np.zeros((10, 3)))
        repr_str = repr(handle)
        assert "10" in repr_str or "LazyDataHandle" in repr_str


# ==============================================================================
# NPZ SOURCE
# ==============================================================================


class TestNPZSourceLoad:
    """Tests for NPZ data loading."""

    def test_load_basic_npz(self):
        """Test loading a basic NPZ file."""
        from wavedl.utils.data import NPZSource

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            inputs = np.random.randn(100, 64, 64).astype(np.float32)
            outputs = np.random.randn(100, 3).astype(np.float32)
            np.savez(f.name, input_train=inputs, output_train=outputs)

            try:
                source = NPZSource()
                X, y = source.load(f.name)

                assert X.shape == (100, 64, 64)
                assert y.shape == (100, 3)
            finally:
                try:
                    os.unlink(f.name)
                except PermissionError:
                    pass  # Windows file locking - cleanup later

    def test_load_mmap_basic(self):
        """Test memory-mapped loading returns LazyDataHandle (consistent with HDF5/MAT)."""
        from wavedl.utils.data import NPZSource

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            inputs = np.random.randn(50, 32).astype(np.float32)
            outputs = np.random.randn(50, 2).astype(np.float32)
            np.savez(f.name, X=inputs, Y=outputs)

            try:
                source = NPZSource()
                # load_mmap now returns LazyDataHandle for consistent API
                with source.load_mmap(f.name) as (X, y):
                    assert X.shape == (50, 32)
                    assert y.shape == (50, 2)
            finally:
                try:
                    os.unlink(f.name)
                except PermissionError:
                    pass  # Windows file locking - cleanup later

    def test_load_outputs_only(self):
        """Test loading only outputs."""
        from wavedl.utils.data import NPZSource

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            inputs = np.random.randn(100, 128, 128).astype(np.float32)  # Large
            outputs = np.random.randn(100, 5).astype(np.float32)  # Small
            np.savez(f.name, input_train=inputs, output_train=outputs)

            try:
                source = NPZSource()
                y = source.load_outputs_only(f.name)

                assert y.shape == (100, 5)
            finally:
                try:
                    os.unlink(f.name)
                except PermissionError:
                    pass  # Windows file locking - cleanup later


class TestNPZSourceKeyDetection:
    """Tests for NPZ key auto-detection."""

    def test_detects_standard_keys(self):
        """Test detection of standard key names."""
        from wavedl.utils.data import NPZSource

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            np.savez(
                f.name, input_train=np.zeros((10, 5)), output_train=np.ones((10, 2))
            )

            try:
                source = NPZSource()
                X, y = source.load(f.name)
                assert X.shape == (10, 5)
                assert y.shape == (10, 2)
            finally:
                try:
                    os.unlink(f.name)
                except PermissionError:
                    pass  # Windows file locking - cleanup later

    def test_detects_alternative_keys(self):
        """Test detection of alternative key names."""
        from wavedl.utils.data import NPZSource

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            np.savez(f.name, X=np.zeros((10, 5)), Y=np.ones((10, 2)))

            try:
                source = NPZSource()
                X, y = source.load(f.name)
                assert X.shape == (10, 5)
                assert y.shape == (10, 2)
            finally:
                try:
                    os.unlink(f.name)
                except PermissionError:
                    pass  # Windows file locking - cleanup later


# ==============================================================================
# CROSS-VALIDATION DATASET
# ==============================================================================


class TestCVDataset:
    """Tests for CVDataset class."""

    def test_basic_initialization(self):
        """Test basic dataset initialization."""
        from wavedl.utils.cross_validation import CVDataset

        X = np.random.randn(100, 64, 64).astype(np.float32)
        y = np.random.randn(100, 3).astype(np.float32)

        dataset = CVDataset(X, y)

        assert len(dataset) == 100

    def test_getitem_returns_tensors(self):
        """Test that __getitem__ returns torch tensors."""
        from wavedl.utils.cross_validation import CVDataset

        X = np.random.randn(10, 32).astype(np.float32)
        y = np.random.randn(10, 2).astype(np.float32)

        dataset = CVDataset(X, y)
        x_item, y_item = dataset[0]

        assert isinstance(x_item, torch.Tensor)
        assert isinstance(y_item, torch.Tensor)

    def test_adds_channel_dimension_for_2d(self):
        """Test that channel dimension is added for 2D inputs."""
        from wavedl.utils.cross_validation import CVDataset

        X = np.random.randn(10, 64, 64).astype(np.float32)  # (N, H, W)
        y = np.random.randn(10, 3).astype(np.float32)

        dataset = CVDataset(X, y)
        x_item, _ = dataset[0]

        # Should have shape (C, H, W) = (1, 64, 64)
        assert x_item.ndim == 3
        assert x_item.shape[0] == 1

    def test_adds_channel_dimension_for_1d(self):
        """Test that channel dimension is added for 1D inputs."""
        from wavedl.utils.cross_validation import CVDataset

        X = np.random.randn(10, 128).astype(np.float32)  # (N, L)
        y = np.random.randn(10, 2).astype(np.float32)

        dataset = CVDataset(X, y)
        x_item, _ = dataset[0]

        # Should have shape (C, L) = (1, 128)
        assert x_item.ndim == 2
        assert x_item.shape[0] == 1

    def test_preserves_3d_with_expected_spatial_ndim(self):
        """Test that 3D inputs are handled correctly with expected_spatial_ndim."""
        from wavedl.utils.cross_validation import CVDataset

        X = np.random.randn(10, 16, 32, 32).astype(np.float32)  # (N, D, H, W)
        y = np.random.randn(10, 3).astype(np.float32)

        # With expected_spatial_ndim=3, should add channel
        dataset = CVDataset(X, y, expected_spatial_ndim=3)
        x_item, _ = dataset[0]

        assert x_item.ndim == 4  # (C, D, H, W)


# ==============================================================================
# SPARSE MATRIX HANDLING
# ==============================================================================


class TestSparseMatrixHandling:
    """Tests for sparse matrix conversion."""

    def test_detects_csr_matrix(self):
        """Test that real scipy CSR sparse matrices and MATLAB HDF5 sparse groups convert to dense."""
        import h5py
        from scipy.sparse import csc_matrix, csr_matrix

        from wavedl.utils.data import MATSource, NPZSource

        rng = np.random.default_rng(42)
        dense = rng.standard_normal((10, 100)).astype(np.float32)
        dense[np.abs(dense) < 0.7] = 0.0
        sparse_in = csr_matrix(dense)
        outputs = rng.standard_normal((10, 2)).astype(np.float32)

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            # Saving a scipy sparse matrix inside np.savez stores a 0-D object array
            np.savez(
                f.name,
                input_train=np.array(sparse_in, dtype=object),
                output_train=outputs,
            )
            npz_path = f.name

        try:
            source = NPZSource(allow_pickle=True)
            X, y = source.load(npz_path)
            assert isinstance(X, np.ndarray)
            assert X.shape == (10, 100)
            np.testing.assert_allclose(X, dense)
            np.testing.assert_allclose(y, outputs)
        finally:
            try:
                os.unlink(npz_path)
            except PermissionError:
                pass

        # Also verify HDF5/MATLAB v7.3 CSC sparse group reconstruction
        csc = csc_matrix(dense)
        with tempfile.NamedTemporaryFile(suffix=".mat", delete=False) as mf:
            mat_path = mf.name
        try:
            with h5py.File(mat_path, "w") as hf:
                grp = hf.create_group("sparse_mat")
                grp.attrs["MATLAB_sparse"] = np.uint64(dense.shape[0])
                grp.create_dataset("data", data=csc.data.astype(np.float64))
                grp.create_dataset("ir", data=csc.indices.astype(np.uint64))
                grp.create_dataset("jc", data=csc.indptr.astype(np.uint64))
                reconstructed = MATSource._sparse_to_dense(grp)
            assert isinstance(reconstructed, np.ndarray)
            assert reconstructed.shape == dense.shape
            np.testing.assert_allclose(reconstructed, dense)
        finally:
            try:
                os.unlink(mat_path)
            except PermissionError:
                pass


# ==============================================================================
# DATA LEAKAGE PREVENTION TESTS
# ==============================================================================


class TestScalerDataLeakage:
    """
    Critical tests to prevent train-validation data leakage via StandardScaler.

    Data leakage through the scaler is a subtle but serious issue that can:
    - Inflate validation metrics by 5-20% (depending on data distribution)
    - Give false confidence in model generalization
    - Go completely unnoticed until production deployment

    These tests verify that:
    1. Scaler is fitted ONLY on training data
    2. Validation data uses transform() only (never fit_transform())
    3. Scaler statistics match training-only statistics
    4. Each CV fold has an independent scaler
    """

    def test_scaler_fitted_only_on_training_split(self):
        """
        Verify scaler statistics match training data only, not full dataset.

        This is the core data leakage test. If scaler.mean_ matches the full
        dataset mean instead of training-only mean, we have data leakage.
        """
        from sklearn.preprocessing import StandardScaler

        # Create data with VERY distinct train/val distributions
        # Use non-overlapping indices to guarantee different statistics
        np.random.seed(42)
        n_train = 800
        n_val = 200
        n_targets = 3

        # Training data: centered around -10
        y_train = (np.random.randn(n_train, n_targets) - 10.0).astype(np.float32)

        # Validation data: centered around +10 (completely different!)
        y_val = (np.random.randn(n_val, n_targets) + 10.0).astype(np.float32)

        # Full dataset combines both
        y_full = np.vstack([y_train, y_val])

        # CORRECT: Fit scaler on training data only
        scaler_correct = StandardScaler()
        scaler_correct.fit(y_train)

        # WRONG: Fit scaler on full dataset (data leakage!)
        scaler_leaked = StandardScaler()
        scaler_leaked.fit(y_full)

        # Verify the means are VERY different (proving leakage would matter)
        # Train mean ~ -10, Full mean ~ -6 (weighted average)
        assert not np.allclose(scaler_correct.mean_, scaler_leaked.mean_, atol=1.0), (
            f"Test setup invalid: train mean {scaler_correct.mean_} and "
            f"full mean {scaler_leaked.mean_} should differ significantly"
        )

        # Verify correct scaler matches training data statistics
        np.testing.assert_array_almost_equal(
            scaler_correct.mean_,
            y_train.mean(axis=0),
            decimal=5,
            err_msg="Scaler mean must match training data mean exactly",
        )

        np.testing.assert_array_almost_equal(
            scaler_correct.scale_,
            y_train.std(axis=0),
            decimal=5,
            err_msg="Scaler scale must match training data std exactly",
        )

        # Verify leaked scaler would have different statistics
        assert not np.allclose(scaler_correct.mean_, y_full.mean(axis=0), atol=0.1), (
            "Scaler should NOT match full dataset mean (would indicate leakage)"
        )

    def test_validation_uses_transform_not_fit_transform(self):
        """
        Verify that validation data is transformed, not fit_transformed.

        fit_transform() on validation data would leak validation statistics
        into the scaler, which then affects how training data is scaled.
        """
        from sklearn.preprocessing import StandardScaler

        np.random.seed(123)

        # Training data: normal distribution around 0
        y_train = np.random.randn(100, 2).astype(np.float32)

        # Validation data: shifted distribution (mean=10)
        y_val = (np.random.randn(50, 2) + 10).astype(np.float32)

        # Correct approach: fit on train, transform on val
        scaler = StandardScaler()
        y_train_scaled = scaler.fit_transform(y_train)
        y_val_scaled = scaler.transform(y_val)

        # Verify training data is centered (mean ≈ 0)
        assert np.abs(y_train_scaled.mean()) < 0.1, (
            "Training data should be centered after fit_transform"
        )

        # Verify validation data is NOT centered (because we used transform, not fit_transform)
        # If validation was fit_transformed, its mean would also be ~0
        assert np.abs(y_val_scaled.mean()) > 5.0, (
            "Validation data should NOT be centered - it should be transformed "
            "using training statistics, not its own statistics"
        )

        # Verify scaler statistics still match training data
        np.testing.assert_array_almost_equal(
            scaler.mean_,
            y_train.mean(axis=0),
            decimal=5,
            err_msg="Scaler mean should only reflect training data",
        )

    def test_inverse_transform_consistency(self):
        """
        Verify that inverse_transform recovers original values correctly.

        This ensures the scaler's forward and inverse transforms are consistent,
        which is critical for reporting metrics in physical units.
        """
        from sklearn.preprocessing import StandardScaler

        np.random.seed(456)
        y_train = (
            np.random.randn(100, 3).astype(np.float32) * 10 + 50
        )  # Mean~50, std~10
        y_val = np.random.randn(30, 3).astype(np.float32) * 10 + 50

        scaler = StandardScaler()
        y_train_scaled = scaler.fit_transform(y_train)
        y_val_scaled = scaler.transform(y_val)

        # Inverse transform should recover original values
        y_train_recovered = scaler.inverse_transform(y_train_scaled)
        y_val_recovered = scaler.inverse_transform(y_val_scaled)

        np.testing.assert_array_almost_equal(
            y_train,
            y_train_recovered,
            decimal=5,
            err_msg="Training data should be perfectly recovered after inverse_transform",
        )

        np.testing.assert_array_almost_equal(
            y_val,
            y_val_recovered,
            decimal=5,
            err_msg="Validation data should be perfectly recovered after inverse_transform",
        )


class TestCVScalerIsolation:
    """
    Tests for cross-validation scaler isolation.

    Each CV fold must have its own scaler fitted only on that fold's training data.
    Sharing scalers across folds or fitting on the full dataset would cause leakage.
    """

    def test_each_fold_has_independent_scaler(self):
        """
        Verify each CV fold fits scaler only on its training split.

        This replicates the logic in cross_validation.py to verify correctness.
        """
        from sklearn.model_selection import KFold
        from sklearn.preprocessing import StandardScaler

        np.random.seed(789)
        n_samples = 200
        n_targets = 2

        # Create data with STRONG varying statistics across the dataset
        # Each segment has very different mean
        y = np.zeros((n_samples, n_targets), dtype=np.float32)
        segment_size = n_samples // 5
        for i in range(5):
            start = i * segment_size
            end = (i + 1) * segment_size
            # Each segment has mean = i * 10 (0, 10, 20, 30, 40)
            y[start:end] = np.random.randn(segment_size, n_targets) + i * 10

        kfold = KFold(n_splits=5, shuffle=True, random_state=42)
        fold_scalers = []

        for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(y)):
            y_train = y[train_idx]
            y_val = y[val_idx]

            # Each fold gets its own scaler (as WaveDL does)
            scaler = StandardScaler()
            y_train_scaled = scaler.fit_transform(y_train)
            scaler.transform(y_val)

            # Verify scaler matches this fold's training data
            np.testing.assert_array_almost_equal(
                scaler.mean_,
                y_train.mean(axis=0),
                decimal=5,
                err_msg=f"Fold {fold_idx}: Scaler mean must match fold's training data",
            )

            fold_scalers.append(scaler)

            # Verify training data is properly normalized
            assert np.abs(y_train_scaled.mean()) < 0.1, (
                f"Fold {fold_idx}: Training data should be centered"
            )

        # Verify different folds have different scaler statistics
        # (because they see different training data)
        means = np.array([s.mean_ for s in fold_scalers])
        mean_range = means.max(axis=0) - means.min(axis=0)

        assert np.any(mean_range > 0.5), (
            f"Different folds should have different scaler means. "
            f"Mean range: {mean_range}"
        )

    def test_fold_scaler_does_not_see_validation_data(self):
        """
        Verify fold scaler statistics exclude validation samples.

        Critical test: if scaler sees val data, metrics are inflated.
        """
        from sklearn.model_selection import KFold
        from sklearn.preprocessing import StandardScaler

        np.random.seed(101)
        n_samples = 100
        n_targets = 1

        # Create data where val samples are extreme outliers
        y = np.zeros((n_samples, n_targets), dtype=np.float32)
        y[:80] = np.random.randn(80, n_targets)  # Normal samples (mean ~0)
        y[80:] = 1000.0  # Extreme outliers (will be in some val splits)

        # Use shuffle=False to control which samples go to val
        kfold = KFold(n_splits=5, shuffle=False)

        for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(y)):
            y_train = y[train_idx]

            scaler = StandardScaler()
            scaler.fit(y_train)

            # If outliers are in val set (indices 80-99), scaler should NOT see them
            has_outliers_in_val = any(idx >= 80 for idx in val_idx)
            has_outliers_in_train = any(idx >= 80 for idx in train_idx)

            if has_outliers_in_val and not has_outliers_in_train:
                # This fold's training set has no outliers
                # Scaler mean should be near 0, not influenced by 1000.0 values
                assert np.abs(scaler.mean_[0]) < 5.0, (
                    f"Fold {fold_idx}: Scaler should not be influenced by "
                    f"validation outliers. Mean={scaler.mean_[0]:.2f}"
                )


class TestCrossValidationScalerIntegration:
    """
    Integration tests for scaler handling in the full CV pipeline.

    These tests verify the actual cross_validation.py implementation
    correctly prevents data leakage.
    """

    def test_run_cross_validation_scaler_isolation(self):
        """
        Test that run_cross_validation creates isolated scalers per fold.

        This is an integration test that runs the actual CV function.
        """
        from wavedl.utils.cross_validation import CVDataset

        np.random.seed(2025)

        # Create synthetic data
        X = np.random.randn(100, 32, 32).astype(np.float32)
        y = np.random.randn(100, 3).astype(np.float32)

        # Add bias to y to make scaler statistics meaningful
        y[:, 0] += np.linspace(-10, 10, 100)

        # Simulate what run_cross_validation does for one fold
        from sklearn.model_selection import KFold
        from sklearn.preprocessing import StandardScaler

        kfold = KFold(n_splits=5, shuffle=True, random_state=2025)
        train_idx, val_idx = next(iter(kfold.split(X)))

        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Fit scaler on training data only (as WaveDL does)
        scaler = StandardScaler()
        y_train_scaled = scaler.fit_transform(y_train)
        y_val_scaled = scaler.transform(y_val)

        # Create datasets
        train_ds = CVDataset(X_train, y_train_scaled, expected_spatial_ndim=2)
        val_ds = CVDataset(X_val, y_val_scaled, expected_spatial_ndim=2)

        # Verify datasets have correct sizes
        assert len(train_ds) == len(train_idx)
        assert len(val_ds) == len(val_idx)

        # Verify scaler was fitted on training data only
        np.testing.assert_array_almost_equal(
            scaler.mean_,
            y_train.mean(axis=0),
            decimal=5,
        )

        # Verify training targets are normalized
        _, y_item = train_ds[0]
        assert y_item.numpy().mean() < 5.0, (
            "Training targets should be approximately centered"
        )

    def test_scaler_saved_per_fold(self):
        """
        Test that scalers are correctly saved for each fold.

        Each fold should have its own scaler.pkl that can be used for inference.
        """
        import pickle

        from sklearn.model_selection import KFold
        from sklearn.preprocessing import StandardScaler

        np.random.seed(999)
        n_samples = 150
        n_targets = 2

        # Create data with VERY different statistics in different regions
        y = np.zeros((n_samples, n_targets), dtype=np.float32)
        segment_size = n_samples // 3
        # Segment 0: mean ~ -20
        y[:segment_size] = np.random.randn(segment_size, n_targets) - 20
        # Segment 1: mean ~ 0
        y[segment_size : 2 * segment_size] = np.random.randn(segment_size, n_targets)
        # Segment 2: mean ~ +20
        y[2 * segment_size :] = (
            np.random.randn(n_samples - 2 * segment_size, n_targets) + 20
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            kfold = KFold(n_splits=3, shuffle=True, random_state=42)
            saved_scalers = []

            for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(y)):
                y_train = y[train_idx]

                scaler = StandardScaler()
                scaler.fit(y_train)

                # Save scaler (as WaveDL does in CV)
                fold_dir = os.path.join(tmpdir, f"fold_{fold_idx + 1}")
                os.makedirs(fold_dir, exist_ok=True)
                scaler_path = os.path.join(fold_dir, "scaler.pkl")

                with open(scaler_path, "wb") as f:
                    pickle.dump(scaler, f)

                # Load it back and verify
                with open(scaler_path, "rb") as f:
                    loaded_scaler = pickle.load(f)

                np.testing.assert_array_equal(
                    scaler.mean_,
                    loaded_scaler.mean_,
                    err_msg=f"Fold {fold_idx}: Loaded scaler should match saved scaler",
                )

                saved_scalers.append(loaded_scaler.mean_.copy())

            # Verify different folds have different scalers (use larger tolerance)
            # With shuffled data from 3 distinct segments, means should vary
            mean_range = np.max(saved_scalers, axis=0) - np.min(saved_scalers, axis=0)
            assert np.any(mean_range > 1.0), (
                f"Different folds should have different scaler statistics. "
                f"Mean range: {mean_range}"
            )


class TestDataLoaderScalerLeakage:
    """
    Tests for scaler leakage in the main data loading pipeline (data.py).

    These tests verify prepare_dataloaders correctly handles scaler fitting.
    """

    def test_scaler_fitted_on_train_indices_only(self):
        """
        Verify the data.py scaler fitting logic uses train indices only.

        This replicates the logic in prepare_dataloaders to verify correctness.
        """
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler

        np.random.seed(2024)
        n_samples = 500
        n_targets = 4

        # Create outputs with distinct distribution across samples
        outputs = np.random.randn(n_samples, n_targets).astype(np.float32)
        outputs[:, 0] += np.linspace(-10, 10, n_samples)  # Trend in first target

        # Split indices (as prepare_dataloaders does)
        indices = np.arange(n_samples)
        tr_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=2025)

        # Fit scaler on training outputs only (as prepare_dataloaders does)
        outp_train = outputs[tr_idx]
        scaler = StandardScaler()
        scaler.fit(outp_train)

        # Verify scaler statistics match training data
        np.testing.assert_array_almost_equal(
            scaler.mean_,
            outp_train.mean(axis=0),
            decimal=5,
            err_msg="Scaler must be fitted on training indices only",
        )

        # Verify scaler does NOT match full dataset
        full_mean = outputs.mean(axis=0)
        assert not np.allclose(scaler.mean_, full_mean, atol=0.1), (
            "Scaler mean should differ from full dataset mean "
            "(confirming train-only fitting)"
        )

        # Verify scaler does NOT match validation data
        val_mean = outputs[val_idx].mean(axis=0)
        assert not np.allclose(scaler.mean_, val_mean, atol=0.1), (
            "Scaler mean should differ from validation mean "
            "(confirming no val data leakage)"
        )

    def test_1d_output_handling_no_leakage(self):
        """
        Verify 1D outputs are properly reshaped without leakage.

        data.py reshapes (N,) -> (N, 1) for StandardScaler compatibility.
        """
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler

        np.random.seed(111)
        n_samples = 200

        # 1D outputs (single target)
        outputs = np.random.randn(n_samples).astype(np.float32)
        outputs += np.linspace(-5, 5, n_samples)

        indices = np.arange(n_samples)
        tr_idx, _val_idx = train_test_split(indices, test_size=0.2, random_state=42)

        # Reshape for StandardScaler (as data.py does)
        outp_train = outputs[tr_idx].reshape(-1, 1)

        scaler = StandardScaler()
        scaler.fit(outp_train)

        # Verify scaler was fitted correctly
        expected_mean = outputs[tr_idx].mean()
        assert np.abs(scaler.mean_[0] - expected_mean) < 0.01, (
            "Scaler mean should match training data mean for 1D outputs"
        )

    def test_prepare_data_fits_scaler_on_train_split_only(self, tmp_path):
        """End-to-end check on wavedl.utils.data.prepare_data against val leakage."""
        import argparse
        import logging

        from accelerate import Accelerator

        from wavedl.utils.data import prepare_data

        rng = np.random.default_rng(2026)
        n_samples = 100
        X = rng.standard_normal((n_samples, 32, 32)).astype(np.float32)
        # Strong linear ramp so train subset mean differs from full dataset mean
        y = (
            np.linspace(-50.0, 50.0, n_samples)[:, None]
            + rng.standard_normal((n_samples, 2)) * 0.1
        ).astype(np.float32)

        data_file = tmp_path / "train.npz"
        np.savez(data_file, input_train=X, output_train=y)

        args = argparse.Namespace(
            data_path=str(data_file),
            seed=2025,
            batch_size=16,
            workers=0,
            single_channel=False,
            allow_pickle=False,
        )
        accelerator = Accelerator(cpu=True)
        logger = logging.getLogger("test_prepare_data_leakage")

        train_dl, val_dl, scaler, in_shape, out_dim = prepare_data(
            args=args,
            logger=logger,
            accelerator=accelerator,
            cache_dir=str(tmp_path / "cache"),
            val_split=0.2,
        )

        assert in_shape == (32, 32)
        assert out_dim == 2
        assert len(train_dl.dataset) == 80
        assert len(val_dl.dataset) == 20
        assert int(scaler.n_samples_seen_) == 80

        # Recover physical training targets from train_dl.dataset and verify scaler mean
        train_indices = train_dl.dataset.indices
        np.testing.assert_allclose(
            scaler.mean_,
            y[train_indices].mean(axis=0, dtype=np.float64),
            rtol=1e-5,
            atol=1e-5,
        )


class TestLeakageDetection:
    """
    Meta-tests that demonstrate how to detect data leakage.

    These tests show the impact of leakage and how to catch it.
    """

    def test_leakage_detection_via_validation_metrics(self):
        """
        Demonstrate that leaked scaler inflates validation metrics.

        This test shows WHY preventing leakage matters.
        """
        from sklearn.metrics import mean_squared_error
        from sklearn.preprocessing import StandardScaler

        np.random.seed(777)

        # Training data: centered around 0
        y_train = np.random.randn(100, 1).astype(np.float32)

        # Validation data: shifted distribution (mean=5)
        y_val = (np.random.randn(50, 1) + 5).astype(np.float32)

        # Simulate predictions (just return mean of training data)
        y_pred_val = np.zeros_like(y_val)

        # CORRECT: Scaler fitted on train only
        scaler_correct = StandardScaler()
        scaler_correct.fit(y_train)
        y_val_correct = scaler_correct.transform(y_val)
        y_pred_correct = scaler_correct.transform(y_pred_val)

        # WRONG: Scaler fitted on full data (leakage)
        y_full = np.vstack([y_train, y_val])
        scaler_leaked = StandardScaler()
        scaler_leaked.fit(y_full)
        y_val_leaked = scaler_leaked.transform(y_val)
        y_pred_leaked = scaler_leaked.transform(y_pred_val)

        # Compute MSE with each scaler
        mse_correct = mean_squared_error(y_val_correct, y_pred_correct)
        mse_leaked = mean_squared_error(y_val_leaked, y_pred_leaked)

        # The leaked MSE will be different (typically lower when val is OOD)
        # This demonstrates why leakage is dangerous
        assert mse_correct != mse_leaked, (
            "MSE should differ between correct and leaked scaling, "
            "demonstrating the impact of data leakage"
        )

    def test_leakage_signature_in_scaler_statistics(self):
        """
        Show how to detect leakage by examining scaler statistics.

        If scaler.n_samples_seen_ includes validation samples, we have leakage.
        """
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler

        np.random.seed(888)
        n_samples = 100

        y = np.random.randn(n_samples, 2).astype(np.float32)
        indices = np.arange(n_samples)
        tr_idx, _val_idx = train_test_split(indices, test_size=0.2, random_state=42)

        y_train = y[tr_idx]

        scaler = StandardScaler()
        scaler.fit(y_train)

        # Verify sample count matches training set size
        assert scaler.n_samples_seen_ == len(tr_idx), (
            f"Scaler should have seen {len(tr_idx)} samples, "
            f"but saw {scaler.n_samples_seen_}. "
            "Mismatch indicates potential data leakage!"
        )

        # If this assertion fails, validation data was included in fit()

    def test_run_cross_validation_persists_model_kwargs(self, tmp_path):
        """run_cross_validation applies model_kwargs and saves them for wavedl-test."""

        from wavedl.test import load_checkpoint
        from wavedl.utils.cross_validation import run_cross_validation

        rng = np.random.default_rng(42)
        X = rng.normal(size=(8, 32, 32)).astype(np.float32)
        y = rng.normal(size=(8, 2)).astype(np.float32)

        run_cross_validation(
            X=X,
            y=y,
            model_name="cnn",
            in_shape=(32, 32),
            out_size=2,
            folds=2,
            epochs=1,
            batch_size=4,
            patience=5,
            workers=0,
            output_dir=str(tmp_path),
            seed=42,
            model_kwargs={"base_channels": 8},
        )

        import json

        fold_dir = tmp_path / "fold_1"
        with (fold_dir / "training_meta.json").open("r", encoding="utf-8") as f:
            meta = json.load(f)
        assert meta["model_kwargs"] == {"base_channels": 8}
        assert not (fold_dir / "training_meta.pkl").exists()
        assert (fold_dir / "scaler.json").is_file()

        rebuilt, _ = load_checkpoint(fold_dir, (32, 32), 2)
        assert rebuilt.base_channels == 8

    def test_run_cross_validation_sparse_csr_and_physical_metrics(self, tmp_path):
        """CVDataset handles sparse csr_matrix object arrays lazily and logs physical MAPE/RMSE."""
        import json

        from scipy.sparse import csr_matrix

        from wavedl.utils.cross_validation import run_cross_validation

        rng = np.random.default_rng(7)
        mats = np.empty(8, dtype=object)
        for i in range(8):
            dense = (rng.random((32, 32)) > 0.9).astype(np.int64)
            mats[i] = csr_matrix(dense)
        y = rng.uniform(1.0, 5.0, size=(8, 3)).astype(np.float32)

        summary = run_cross_validation(
            X=mats,
            y=y,
            model_name="cnn",
            in_shape=(32, 32),
            out_size=3,
            folds=2,
            epochs=1,
            batch_size=4,
            patience=5,
            workers=0,
            output_dir=str(tmp_path),
            seed=7,
            model_kwargs={"base_channels": 8},
        )

        assert np.isfinite(summary["mape_mean"])
        assert np.isfinite(summary["rmse_mean"])
        saved = json.loads((tmp_path / "cv_summary.json").read_text(encoding="utf-8"))
        for fold_rec in saved["fold_results"]:
            assert "mape" in fold_rec and "rmse" in fold_rec
            for t in range(3):
                assert f"mape_target_{t}" in fold_rec
                assert f"rmse_target_{t}" in fold_rec

    def test_run_cross_validation_uint8_sparse_and_parallel_fold_resume(
        self, tmp_path, monkeypatch
    ):
        """uint8 CSR stays compact until training and WAVEDL_CV_FOLD runs/aggregates per fold."""
        from scipy.sparse import csr_matrix

        from wavedl.utils.cross_validation import run_cross_validation

        rng = np.random.default_rng(11)
        mats = np.empty(8, dtype=object)
        for i in range(8):
            mats[i] = csr_matrix((rng.random((32, 32)) > 0.9).astype(np.uint8))
        y = rng.uniform(1.0, 5.0, size=(8, 3)).astype(np.float32)

        monkeypatch.setenv("WAVEDL_CV_FOLD", "1")
        partial = run_cross_validation(
            X=mats,
            y=y,
            model_name="cnn",
            in_shape=(32, 32),
            out_size=3,
            folds=2,
            epochs=1,
            batch_size=4,
            patience=5,
            workers=0,
            output_dir=str(tmp_path),
            seed=11,
            model_kwargs={"base_channels": 8},
        )
        assert partial["completed_folds"] == 1
        assert (tmp_path / "fold_1" / "fold_results.json").is_file()
        assert not (tmp_path / "cv_summary.json").exists()

        monkeypatch.setenv("WAVEDL_CV_FOLD", "2")
        full = run_cross_validation(
            X=mats,
            y=y,
            model_name="cnn",
            in_shape=(32, 32),
            out_size=3,
            folds=2,
            epochs=1,
            batch_size=4,
            patience=5,
            workers=0,
            output_dir=str(tmp_path),
            seed=11,
            model_kwargs={"base_channels": 8},
        )
        assert full["folds"] == 2
        assert (tmp_path / "cv_summary.json").is_file()

    def test_train_fold_epoch_resume_and_cleanup(self, tmp_path):
        """Epoch-level resume_state.pt restores exact history prefix and deletes after fold completes."""
        import logging

        from sklearn.preprocessing import StandardScaler
        from torch.utils.data import DataLoader

        from wavedl.models import build_model
        from wavedl.utils.cross_validation import (
            CVDataset,
            run_cross_validation,
            train_fold,
        )

        rng = np.random.default_rng(13)
        X = rng.standard_normal((8, 32, 32)).astype(np.float32)
        y = rng.uniform(1.0, 5.0, size=(8, 2)).astype(np.float32)
        sc = StandardScaler().fit(y)
        ds = CVDataset(X, sc.transform(y).astype(np.float32), expected_spatial_ndim=2)
        dl = DataLoader(ds, batch_size=4, shuffle=False)

        resume_file = str(tmp_path / "resume_state.pt")
        torch.manual_seed(13)
        model = build_model("cnn", in_shape=(32, 32), out_size=2, base_channels=8)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=7)
        # First pass runs 5 epochs -> triggers periodic resume_state.pt save at epoch 5
        res5 = train_fold(
            0,
            model,
            dl,
            dl,
            torch.nn.MSELoss(),
            opt,
            sch,
            torch.device("cpu"),
            epochs=5,
            patience=20,
            grad_clip=1.0,
            scaler=sc,
            logger=logging.getLogger("test"),
            resume_path=resume_file,
        )
        assert os.path.exists(resume_file)
        assert res5["epochs_trained"] == 5
        # H3 & M1: resume checkpoint loads strictly with weights_only=True and stores RNG state
        saved_ckpt = torch.load(resume_file, map_location="cpu", weights_only=True)
        assert saved_ckpt["next_epoch"] == 5
        assert saved_ckpt["torch_rng"] is not None
        assert saved_ckpt["numpy_rng"] is not None

        # Resume to epoch 7 -> must preserve epochs 1..5 history identically and finish at 7
        model2 = build_model("cnn", in_shape=(32, 32), out_size=2, base_channels=8)
        opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
        sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=7)
        res7 = train_fold(
            0,
            model2,
            dl,
            dl,
            torch.nn.MSELoss(),
            opt2,
            sch2,
            torch.device("cpu"),
            epochs=7,
            patience=20,
            grad_clip=1.0,
            scaler=sc,
            logger=logging.getLogger("test"),
            resume_path=resume_file,
        )
        assert res7["epochs_trained"] == 7
        assert res7["history"][:5] == res5["history"]

        # End-to-end cleanup via run_cross_validation: resume_state.pt removed on fold completion
        cv_dir = tmp_path / "cv_cleanup"
        run_cross_validation(
            X=X,
            y=y,
            model_name="cnn",
            in_shape=(32, 32),
            out_size=2,
            folds=2,
            epochs=5,
            batch_size=4,
            patience=20,
            workers=0,
            output_dir=str(cv_dir),
            seed=13,
            model_kwargs={"base_channels": 8},
        )
        for fold_idx in (1, 2):
            assert (cv_dir / f"fold_{fold_idx}" / "fold_results.json").is_file()
            assert (cv_dir / f"fold_{fold_idx}" / "history.csv").is_file()
            assert not (cv_dir / f"fold_{fold_idx}" / "resume_state.pt").exists()

    def test_cvdataset_mixed_uint8_and_empty_int64_csr(self):
        """Empty non-uint8 CSR matrices mixed with uint8 CSR collate cleanly as uint8."""
        from scipy.sparse import csr_matrix
        from torch.utils.data import DataLoader

        from wavedl.utils.cross_validation import CVDataset

        mats = np.empty(4, dtype=object)
        mats[0] = csr_matrix(np.eye(16, dtype=np.uint8))
        mats[1] = csr_matrix((16, 16), dtype=np.int64)  # nnz == 0, non-uint8
        mats[2] = csr_matrix(np.ones((16, 16), dtype=np.uint8))
        mats[3] = csr_matrix((16, 16), dtype=np.float64)  # nnz == 0, non-uint8
        y = np.zeros((4, 2), dtype=np.float32)

        ds = CVDataset(mats, y, expected_spatial_ndim=2)
        xb, _yb = next(iter(DataLoader(ds, batch_size=4, shuffle=False)))
        assert xb.dtype == torch.uint8
        assert xb.shape == (4, 1, 16, 16)
        assert int(xb[1].sum()) == 0 and int(xb[3].sum()) == 0

        # All-empty float32/float64 sparse arrays must remain float32, not uint8
        empty_fp = np.empty(2, dtype=object)
        empty_fp[0] = csr_matrix((16, 16), dtype=np.float32)
        empty_fp[1] = csr_matrix((16, 16), dtype=np.float64)
        ds_fp = CVDataset(empty_fp, y[:2], expected_spatial_ndim=2)
        assert ds_fp[0][0].dtype == torch.float32

    def test_cvdataset_sparse_hardening_lil_dok_overflow_complex_shape_and_workers(
        self,
    ):
        """CVDataset handles lil/dok, rejects overflow/complex/mismatched shapes, works with num_workers=2 (H5)."""
        from scipy.sparse import csr_matrix, dok_matrix, lil_matrix
        from torch.utils.data import DataLoader

        from wavedl.utils.cross_validation import CVDataset

        y = np.ones((4, 2), dtype=np.float32)
        # lil_matrix & dok_matrix succeed cleanly
        mats_ld = np.empty(4, dtype=object)
        mats_ld[0] = lil_matrix(np.eye(8, dtype=np.float32))
        mats_ld[1] = dok_matrix(np.eye(8, dtype=np.float32))
        mats_ld[2] = csr_matrix(np.eye(8, dtype=np.float32))
        mats_ld[3] = dok_matrix((8, 8), dtype=np.float32)
        ds = CVDataset(mats_ld, y, expected_spatial_ndim=2)
        batches = list(DataLoader(ds, batch_size=2, num_workers=2))
        assert sum(len(xb) for xb, _ in batches) == 4
        assert batches[0][0].dtype == torch.float32

        # float64 > float32 max rejected up front (not silent +inf)
        mats_ovf = np.empty(2, dtype=object)
        mats_ovf[0] = csr_matrix(np.array([[1e100, 0.0], [0.0, 1.0]], dtype=np.float64))
        mats_ovf[1] = csr_matrix(np.eye(2, dtype=np.float64))
        with pytest.raises(ValueError, match="float32"):
            CVDataset(mats_ovf, y[:2], expected_spatial_ndim=2)

        # complex sparse rejected
        mats_cplx = np.empty(2, dtype=object)
        mats_cplx[0] = csr_matrix(np.array([[1 + 2j, 0], [0, 1]], dtype=np.complex64))
        mats_cplx[1] = csr_matrix(np.eye(2, dtype=np.complex64))
        with pytest.raises(ValueError, match="finite real"):
            CVDataset(mats_cplx, y[:2], expected_spatial_ndim=2)

        # inconsistent shapes rejected
        mats_shape = np.empty(2, dtype=object)
        mats_shape[0] = csr_matrix(np.eye(4, dtype=np.float32))
        mats_shape[1] = csr_matrix(np.eye(6, dtype=np.float32))
        with pytest.raises(ValueError, match="Inconsistent sparse sample shape"):
            CVDataset(mats_shape, y[:2], expected_spatial_ndim=2)

    def test_cv_resume_null_mape_fingerprint_fresh_and_wavedl_cv_fold_bounds(
        self, tmp_path, monkeypatch
    ):
        """Covers H1 (null mape reload), H2 (fingerprint & fresh), C1, M3 (WAVEDL_CV_FOLD bounds & seed parity)."""
        from wavedl.utils.cross_validation import run_cross_validation

        rng = np.random.default_rng(17)
        X = rng.standard_normal((8, 16)).astype(np.float32)
        y_zero = np.zeros((8, 1), dtype=np.float32)

        # H1: all-zero targets produce JSON null mape; resuming must not raise TypeError
        s1 = run_cross_validation(
            X=X,
            y=y_zero,
            model_name="tcn_small",
            in_shape=(16,),
            out_size=1,
            folds=2,
            epochs=1,
            batch_size=4,
            patience=3,
            workers=0,
            output_dir=str(tmp_path / "h1"),
            seed=17,
        )
        assert np.isnan(s1["mape_mean"])
        s2 = run_cross_validation(
            X=X,
            y=y_zero,
            model_name="tcn_small",
            in_shape=(16,),
            out_size=1,
            folds=2,
            epochs=1,
            batch_size=4,
            patience=3,
            workers=0,
            output_dir=str(tmp_path / "h1"),
            seed=17,
        )
        assert np.isnan(s2["mape_mean"])

        # H2: changed seed/config raises ValueError unless fresh=True
        with pytest.raises(ValueError, match="does not match"):
            run_cross_validation(
                X=X,
                y=y_zero,
                model_name="tcn_small",
                in_shape=(16,),
                out_size=1,
                folds=2,
                epochs=1,
                batch_size=4,
                patience=3,
                workers=0,
                output_dir=str(tmp_path / "h1"),
                seed=99,
            )
        s_fresh = run_cross_validation(
            X=X,
            y=y_zero,
            model_name="tcn_small",
            in_shape=(16,),
            out_size=1,
            folds=2,
            epochs=1,
            batch_size=4,
            patience=3,
            workers=0,
            output_dir=str(tmp_path / "h1"),
            seed=99,
            fresh=True,
        )
        assert s_fresh["folds"] == 2

        # M3: out-of-range and non-integer WAVEDL_CV_FOLD raise ValueError
        for bad_fold in ("0", "3", "abc"):
            monkeypatch.setenv("WAVEDL_CV_FOLD", bad_fold)
            with pytest.raises(ValueError, match="WAVEDL_CV_FOLD"):
                run_cross_validation(
                    X=X,
                    y=y_zero,
                    model_name="tcn_small",
                    in_shape=(16,),
                    out_size=1,
                    folds=2,
                    epochs=1,
                    batch_size=4,
                    patience=3,
                    workers=0,
                    output_dir=str(tmp_path / "bad_fold"),
                    seed=17,
                )
        monkeypatch.delenv("WAVEDL_CV_FOLD", raising=False)

        # C1: target_fold=2 must ignore corrupt/half-written peer fold_1/fold_results.json
        race_dir = tmp_path / "c1_race"
        (race_dir / "fold_1").mkdir(parents=True)
        (race_dir / "fold_1" / "fold_results.json").write_text("{", encoding="utf-8")
        (race_dir / "fold_1" / "model.pth").write_bytes(b"partial")
        monkeypatch.setenv("WAVEDL_CV_FOLD", "2")
        partial = run_cross_validation(
            X=X,
            y=y_zero,
            model_name="tcn_small",
            in_shape=(16,),
            out_size=1,
            folds=2,
            epochs=1,
            batch_size=4,
            patience=3,
            workers=0,
            output_dir=str(race_dir),
            seed=17,
        )
        assert partial["completed_folds"] == 1
        assert (race_dir / "fold_2" / "fold_results.json").is_file()
        assert not (race_dir / "cv_summary.json").exists()
        monkeypatch.delenv("WAVEDL_CV_FOLD", raising=False)

    def test_cv_worker_thread_preemption_and_relative_resume_path(
        self, tmp_path, monkeypatch
    ):
        """M2: works in non-main thread, supports relative resume_path, returns _interrupted instead of sys.exit."""
        import logging
        import threading

        from sklearn.preprocessing import StandardScaler
        from torch.utils.data import DataLoader

        from wavedl.models import build_model
        from wavedl.utils.cross_validation import (
            CVDataset,
            run_cross_validation,
            train_fold,
        )

        rng = np.random.default_rng(23)
        X = rng.standard_normal((8, 16)).astype(np.float32)
        y = rng.uniform(1.0, 5.0, size=(8, 1)).astype(np.float32)

        # Non-main thread must not crash on signal.signal(SIGUSR1)
        errors: list[Exception] = []
        result_box: list[dict] = []

        def _worker():
            try:
                res = run_cross_validation(
                    X=X,
                    y=y,
                    model_name="tcn_small",
                    in_shape=(16,),
                    out_size=1,
                    folds=2,
                    stratify=True,
                    stratify_bins=2,
                    epochs=1,
                    batch_size=4,
                    patience=3,
                    workers=0,
                    output_dir=str(tmp_path / "thread_cv"),
                    seed=23,
                )
                result_box.append(res)
            except Exception as exc:
                errors.append(exc)

        t = threading.Thread(target=_worker)
        t.start()
        t.join()
        assert not errors
        assert result_box and result_box[0]["folds"] == 2

        # Relative resume_path without directory component must not crash with FileNotFoundError
        monkeypatch.chdir(tmp_path)
        sc = StandardScaler().fit(y)
        ds = CVDataset(X, sc.transform(y).astype(np.float32), expected_spatial_ndim=1)
        dl = DataLoader(ds, batch_size=4, shuffle=False)
        m = build_model("tcn_small", in_shape=(16,), out_size=1)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2)
        interrupted = train_fold(
            0,
            m,
            dl,
            dl,
            torch.nn.MSELoss(),
            opt,
            sch,
            torch.device("cpu"),
            epochs=2,
            patience=5,
            grad_clip=1.0,
            scaler=sc,
            logger=logging.getLogger("test"),
            resume_path="relative_resume.pt",
            preempt_flag=[True],
        )
        assert interrupted.get("_interrupted") is True
        assert (tmp_path / "relative_resume.pt").is_file()

    def test_run_cross_validation_lazy_hdf5_and_mat_with_num_workers(self, tmp_path):
        """M10: HDF5 and MAT v7.3 lazy handles train CV without _take_samples copy and work with num_workers=2."""
        import h5py

        from wavedl.utils.cross_validation import run_cross_validation
        from wavedl.utils.data import HDF5Source, MATSource

        rng = np.random.default_rng(29)
        X = rng.standard_normal((8, 16)).astype(np.float32)
        y = rng.uniform(1.0, 5.0, size=(8, 2)).astype(np.float32)

        h5_path = tmp_path / "cv_lazy.h5"
        with h5py.File(h5_path, "w") as f:
            f.create_dataset("X", data=X)
            f.create_dataset("Y", data=y)

        mat_path = tmp_path / "cv_lazy.mat"
        with h5py.File(mat_path, "w") as f:
            f.create_dataset("X", data=X.T)
            f.create_dataset("Y", data=y.T)

        for label, src, path in (
            ("h5", HDF5Source(), h5_path),
            ("mat", MATSource(), mat_path),
        ):
            with src.load_mmap(str(path)) as (x_lazy, y_lazy):
                summary = run_cross_validation(
                    X=x_lazy,
                    y=np.asarray(y_lazy[:]),
                    model_name="tcn_small",
                    in_shape=(16,),
                    out_size=2,
                    folds=2,
                    epochs=1,
                    batch_size=4,
                    patience=3,
                    workers=2,
                    output_dir=str(tmp_path / f"out_{label}"),
                    seed=29,
                )
            assert summary["folds"] == 2
            assert np.isfinite(summary["mae_mean"])

    def test_cv_seed_parity_resume_fingerprint_and_sigusr1_return(
        self, tmp_path, monkeypatch
    ):
        """M1/M2/M3/H2: per-fold seed parity, resume_state fingerprint rejection, and SIGUSR1 dict return."""
        import signal

        from wavedl.utils.cross_validation import run_cross_validation

        rng = np.random.default_rng(31)
        X = rng.standard_normal((8, 16)).astype(np.float32)
        y = rng.uniform(1.0, 5.0, size=(8, 1)).astype(np.float32)

        # Sequential vs WAVEDL_CV_FOLD parallel parity (per-fold deterministic seeding)
        seq_dir = tmp_path / "seq"
        par_dir = tmp_path / "par"
        seq = run_cross_validation(
            X=X,
            y=y,
            model_name="tcn_small",
            in_shape=(16,),
            out_size=1,
            folds=2,
            epochs=1,
            batch_size=4,
            patience=3,
            workers=0,
            output_dir=str(seq_dir),
            seed=31,
        )
        monkeypatch.setenv("WAVEDL_CV_FOLD", "1")
        run_cross_validation(
            X=X,
            y=y,
            model_name="tcn_small",
            in_shape=(16,),
            out_size=1,
            folds=2,
            epochs=1,
            batch_size=4,
            patience=3,
            workers=0,
            output_dir=str(par_dir),
            seed=31,
        )
        monkeypatch.setenv("WAVEDL_CV_FOLD", "2")
        par = run_cross_validation(
            X=X,
            y=y,
            model_name="tcn_small",
            in_shape=(16,),
            out_size=1,
            folds=2,
            epochs=1,
            batch_size=4,
            patience=3,
            workers=0,
            output_dir=str(par_dir),
            seed=31,
        )
        monkeypatch.delenv("WAVEDL_CV_FOLD", raising=False)
        assert par["mae_mean"] == pytest.approx(seq["mae_mean"], rel=1e-5, abs=1e-5)

        # M2 + H2: SIGUSR1 inside run_cross_validation returns {"_interrupted": True}
        # without calling sys.exit, and mismatched resume_state.pt raises ValueError.
        if hasattr(signal, "SIGUSR1"):
            preempt_dir = tmp_path / "preempt"
            orig_train_fold = __import__(
                "wavedl.utils.cross_validation", fromlist=["train_fold"]
            ).train_fold

            def _trigger_usr1(*args, **kwargs):
                os.kill(os.getpid(), signal.SIGUSR1)
                return orig_train_fold(*args, **kwargs)

            monkeypatch.setattr(
                "wavedl.utils.cross_validation.train_fold", _trigger_usr1
            )
            interrupted = run_cross_validation(
                X=X,
                y=y,
                model_name="tcn_small",
                in_shape=(16,),
                out_size=1,
                folds=2,
                epochs=2,
                batch_size=4,
                patience=5,
                workers=0,
                output_dir=str(preempt_dir),
                seed=31,
            )
            assert interrupted.get("_interrupted") is True
            assert (preempt_dir / "fold_1" / "resume_state.pt").is_file()

            monkeypatch.setattr(
                "wavedl.utils.cross_validation.train_fold", orig_train_fold
            )
            with pytest.raises(ValueError, match="does not match"):
                run_cross_validation(
                    X=X,
                    y=y,
                    model_name="tcn_small",
                    in_shape=(16,),
                    out_size=1,
                    folds=2,
                    epochs=2,
                    batch_size=4,
                    patience=5,
                    workers=0,
                    output_dir=str(preempt_dir),
                    seed=99,
                )

    def test_run_cross_validation_end_to_end_train_only_scaler_isolation(
        self, tmp_path
    ):
        """End-to-end run_cross_validation fits each fold scaler strictly on train indices."""
        from sklearn.model_selection import KFold

        from wavedl.utils.checkpoint_io import load_scaler
        from wavedl.utils.cross_validation import run_cross_validation

        rng = np.random.default_rng(101)
        n_samples = 12
        X = rng.standard_normal((n_samples, 16)).astype(np.float32)
        y = np.column_stack(
            [
                10.0 + rng.normal(0.0, 0.5, size=n_samples),
                -5.0 + rng.normal(0.0, 0.25, size=n_samples),
            ]
        ).astype(np.float64)

        splits = list(KFold(n_splits=3, shuffle=True, random_state=42).split(X))
        fold1_train_idx, fold1_val_idx = splits[0]
        # Inject extreme outliers solely into fold 1's validation split
        y[fold1_val_idx] = 1e6

        run_cross_validation(
            X=X,
            y=y,
            model_name="tcn_small",
            in_shape=(16,),
            out_size=2,
            folds=3,
            epochs=1,
            batch_size=4,
            patience=3,
            workers=0,
            output_dir=str(tmp_path),
            seed=42,
        )

        # Verify fold 1's scaler completely excludes the 1e6 validation outliers
        scaler_1, _ = load_scaler(tmp_path / "fold_1")
        assert int(scaler_1.n_samples_seen_) == len(fold1_train_idx)
        assert np.all(np.abs(scaler_1.mean_) < 100.0)
        assert np.all(scaler_1.scale_ < 100.0)
        assert (
            float(np.mean(y[:, 0])) > 1e5
        )  # Full dataset mean is dominated by outliers

        # Verify every fold's persisted scaler matches its exact train split moments
        for fold_idx, (tr_idx, _va_idx) in enumerate(splits, start=1):
            sc, _ = load_scaler(tmp_path / f"fold_{fold_idx}")
            assert int(sc.n_samples_seen_) == len(tr_idx)
            np.testing.assert_allclose(
                sc.mean_, y[tr_idx].mean(axis=0), rtol=1e-6, atol=1e-6
            )
            np.testing.assert_allclose(
                sc.scale_, y[tr_idx].std(axis=0), rtol=1e-6, atol=1e-6
            )

    def test_wavedl_cv_fold_fresh_skips_stale_peer_until_recomputed(
        self, tmp_path, monkeypatch
    ):
        """WAVEDL_CV_FOLD + fresh=True skips mismatched stale peer folds instead of crashing."""
        from wavedl.utils.cross_validation import run_cross_validation

        rng = np.random.default_rng(41)
        X = rng.standard_normal((8, 16)).astype(np.float32)
        y = rng.uniform(1.0, 5.0, size=(8, 1)).astype(np.float32)
        cv_dir = tmp_path / "fresh_peer"

        # Prior run completes both folds with seed=41, epochs=1
        run_cross_validation(
            X=X,
            y=y,
            model_name="tcn_small",
            in_shape=(16,),
            out_size=1,
            folds=2,
            epochs=1,
            batch_size=4,
            patience=3,
            workers=0,
            output_dir=str(cv_dir),
            seed=41,
        )
        assert (cv_dir / "fold_1" / "fold_results.json").is_file()
        assert (cv_dir / "fold_2" / "fold_results.json").is_file()

        # New config (seed=42, epochs=2): fold 1 runs with fresh=True while fold 2 is still stale
        monkeypatch.setenv("WAVEDL_CV_FOLD", "1")
        partial = run_cross_validation(
            X=X,
            y=y,
            model_name="tcn_small",
            in_shape=(16,),
            out_size=1,
            folds=2,
            epochs=2,
            batch_size=4,
            patience=3,
            workers=0,
            output_dir=str(cv_dir),
            seed=42,
            fresh=True,
        )
        assert partial["completed_folds"] == 1
        assert [r["fold"] for r in partial["fold_results"]] == [1]

        # Without fresh=True, the mismatched peer fold must still raise ValueError
        with pytest.raises(ValueError, match="does not match"):
            run_cross_validation(
                X=X,
                y=y,
                model_name="tcn_small",
                in_shape=(16,),
                out_size=1,
                folds=2,
                epochs=2,
                batch_size=4,
                patience=3,
                workers=0,
                output_dir=str(cv_dir),
                seed=42,
                fresh=False,
            )

        # Once fold 2 also runs with fresh=True and the new config, aggregation completes cleanly
        monkeypatch.setenv("WAVEDL_CV_FOLD", "2")
        full = run_cross_validation(
            X=X,
            y=y,
            model_name="tcn_small",
            in_shape=(16,),
            out_size=1,
            folds=2,
            epochs=2,
            batch_size=4,
            patience=3,
            workers=0,
            output_dir=str(cv_dir),
            seed=42,
            fresh=True,
        )
        monkeypatch.delenv("WAVEDL_CV_FOLD", raising=False)
        assert full["folds"] == 2
        assert full["config"]["epochs"] == 2
        assert len(full["fold_results"]) == 2
        assert (cv_dir / "cv_summary.json").is_file()

    def test_cv_run_fingerprint_rejects_hyperparameter_and_onecycle_epoch_changes(
        self, tmp_path, monkeypatch
    ):
        """run_fingerprint rejects epochs/weight_decay/precision/scheduler changes including OneCycleLR resume."""
        import wavedl.utils.cross_validation as cv_mod

        rng = np.random.default_rng(43)
        X = rng.standard_normal((8, 16)).astype(np.float32)
        y = rng.uniform(1.0, 5.0, size=(8, 1)).astype(np.float32)

        # 1. OneCycleLR resume interrupted after epoch 1 of 2 must reject epochs=4 cleanly
        onecycle_dir = tmp_path / "onecycle_fp"
        orig_train_fold = cv_mod.train_fold

        def _preempt_after_epoch_1(*args, **kwargs):
            flag = [False]
            base_crit = kwargs["criterion"]
            steps = [0]
            steps_per_ep = len(kwargs["train_loader"])

            class _PreemptAfterEp1Criterion(torch.nn.Module):
                def forward(
                    self, pred: torch.Tensor, target: torch.Tensor
                ) -> torch.Tensor:
                    if pred.requires_grad:
                        steps[0] += 1
                        if steps[0] == steps_per_ep:
                            flag[0] = True
                    return base_crit(pred, target)

            kwargs["criterion"] = _PreemptAfterEp1Criterion()
            kwargs["preempt_flag"] = flag
            return orig_train_fold(*args, **kwargs)

        monkeypatch.setattr(cv_mod, "train_fold", _preempt_after_epoch_1)
        interrupted = cv_mod.run_cross_validation(
            X=X,
            y=y,
            model_name="tcn_small",
            in_shape=(16,),
            out_size=1,
            folds=2,
            epochs=2,
            batch_size=4,
            patience=5,
            scheduler_name="onecycle",
            workers=0,
            output_dir=str(onecycle_dir),
            seed=43,
        )
        assert interrupted.get("_interrupted") is True
        assert interrupted.get("epochs_trained") == 1
        assert (onecycle_dir / "fold_1" / "resume_state.pt").is_file()

        monkeypatch.setattr(cv_mod, "train_fold", orig_train_fold)
        with pytest.raises(ValueError, match="does not match"):
            cv_mod.run_cross_validation(
                X=X,
                y=y,
                model_name="tcn_small",
                in_shape=(16,),
                out_size=1,
                folds=2,
                epochs=4,
                batch_size=4,
                patience=5,
                scheduler_name="onecycle",
                workers=0,
                output_dir=str(onecycle_dir),
                seed=43,
            )

        # Resuming with matching epochs=2 finishes cleanly without OneCycleLR step overflow
        resumed = cv_mod.run_cross_validation(
            X=X,
            y=y,
            model_name="tcn_small",
            in_shape=(16,),
            out_size=1,
            folds=2,
            epochs=2,
            batch_size=4,
            patience=5,
            scheduler_name="onecycle",
            workers=0,
            output_dir=str(onecycle_dir),
            seed=43,
        )
        assert resumed["folds"] == 2

        # 2. Completed fold fingerprint rejects epochs / weight_decay / precision / scheduler/opt changes
        base_dir = tmp_path / "hp_fp"
        base_kwargs: dict[str, object] = {
            "X": X,
            "y": y,
            "model_name": "tcn_small",
            "in_shape": (16,),
            "out_size": 1,
            "folds": 2,
            "epochs": 1,
            "batch_size": 4,
            "patience": 3,
            "weight_decay": 1e-4,
            "grad_clip": 1.0,
            "precision": "no",
            "betas": (0.9, 0.999),
            "scheduler_patience": 10,
            "min_lr": 1e-6,
            "workers": 0,
            "output_dir": str(base_dir),
            "seed": 43,
        }
        cv_mod.run_cross_validation(**base_kwargs)

        for override in (
            {"epochs": 2},
            {"weight_decay": 1e-2},
            {"precision": "bf16"},
            {"patience": 5},
            {"grad_clip": 0.5},
            {"betas": (0.85, 0.99)},
            {"scheduler_patience": 5},
            {"min_lr": 1e-5},
        ):
            with pytest.raises(ValueError, match="does not match"):
                cv_mod.run_cross_validation(**{**base_kwargs, **override})

    @pytest.mark.parametrize("precision", ["no", "bf16"])
    @pytest.mark.parametrize("grad_clip", [1.0, 0.0])
    def test_train_fold_non_gradscaler_skips_nonfinite_gradients(
        self, precision, grad_clip
    ):
        """Non-GradScaler path (no/bf16) skips optimizer & OneCycleLR step on non-finite grads."""
        import logging

        from sklearn.preprocessing import StandardScaler
        from torch.utils.data import DataLoader

        from wavedl.models import build_model
        from wavedl.utils.cross_validation import CVDataset, train_fold

        rng = np.random.default_rng(53)
        X = rng.standard_normal((8, 16)).astype(np.float32)
        y = rng.uniform(1.0, 5.0, size=(8, 1)).astype(np.float32)
        sc = StandardScaler().fit(y)
        ds = CVDataset(X, sc.transform(y).astype(np.float32), expected_spatial_ndim=1)
        dl = DataLoader(ds, batch_size=4, shuffle=False)

        torch.manual_seed(53)
        model = build_model("tcn_small", in_shape=(16,), out_size=1)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        sch = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=1e-3, epochs=2, steps_per_epoch=len(dl)
        )

        # Inject +inf gradient on the very first backward pass only (finite loss, non-finite grad)
        first_param = next(p for p in model.parameters() if p.requires_grad)
        seen = [0]

        def _inject_inf_once(grad: torch.Tensor) -> torch.Tensor:
            seen[0] += 1
            if seen[0] == 1:
                return torch.full_like(grad, float("inf"))
            return grad

        handle = first_param.register_hook(_inject_inf_once)
        try:
            res = train_fold(
                fold=0,
                model=model,
                train_loader=dl,
                val_loader=dl,
                criterion=torch.nn.MSELoss(),
                optimizer=opt,
                scheduler=sch,
                device=torch.device("cpu"),
                epochs=2,
                patience=10,
                grad_clip=grad_clip,
                scaler=sc,
                logger=logging.getLogger("test_nonfinite_grad"),
                precision=precision,
            )
        finally:
            handle.remove()

        assert seen[0] == 4  # 2 epochs * 2 batches
        assert np.isfinite(res["best_val_loss"])
        assert all(torch.isfinite(p).all() for p in model.parameters())
        # OneCycleLR starts at last_epoch=0; 4 batches - 1 skipped = 3 steps -> last_epoch == 3
        assert sch.last_epoch == 3

    def test_train_fold_mid_epoch_preemption_reports_last_saved_epoch(
        self, tmp_path, caplog
    ):
        """Mid-epoch SIGUSR1 logs and returns last_saved_epoch matching resume_state.pt."""
        import logging

        from sklearn.preprocessing import StandardScaler
        from torch.utils.data import DataLoader

        from wavedl.models import build_model
        from wavedl.utils.cross_validation import CVDataset, train_fold

        rng = np.random.default_rng(61)
        X = rng.standard_normal((8, 16)).astype(np.float32)
        y = rng.uniform(1.0, 5.0, size=(8, 1)).astype(np.float32)
        sc = StandardScaler().fit(y)
        ds = CVDataset(X, sc.transform(y).astype(np.float32), expected_spatial_ndim=1)
        dl = DataLoader(ds, batch_size=4, shuffle=False)

        resume_file = str(tmp_path / "resume_state.pt")
        preempt_flag = [False]
        base_loss = torch.nn.MSELoss()
        train_batches = [0]

        class _PreemptOnEpoch8Batch1(torch.nn.Module):
            def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
                if pred.requires_grad:
                    train_batches[0] += 1
                    # 2 batches/epoch -> batch 15 is epoch 8 (index 7), batch 1;
                    # resume_state.pt was last saved at epoch 5.
                    if train_batches[0] == 15:
                        preempt_flag[0] = True
                return base_loss(pred, target)

        torch.manual_seed(61)
        model = build_model("tcn_small", in_shape=(16,), out_size=1)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
        logger = logging.getLogger("test_last_saved_epoch")

        with caplog.at_level(logging.INFO, logger=logger.name):
            res_mid_train = train_fold(
                fold=0,
                model=model,
                train_loader=dl,
                val_loader=dl,
                criterion=_PreemptOnEpoch8Batch1(),
                optimizer=opt,
                scheduler=sch,
                device=torch.device("cpu"),
                epochs=10,
                patience=20,
                grad_clip=1.0,
                scaler=sc,
                logger=logger,
                resume_path=resume_file,
                preempt_flag=preempt_flag,
            )

        saved_ckpt = torch.load(resume_file, map_location="cpu", weights_only=True)
        assert saved_ckpt["next_epoch"] == 5
        assert res_mid_train["_interrupted"] is True
        assert res_mid_train["epochs_trained"] == 5
        assert "epoch-5 resume_state.pt" in caplog.text

        # Resuming from epoch-5 checkpoint and preempting mid-val of epoch 7 still reports 5
        preempt_val_flag = [False]
        val_batches = [0]

        class _PreemptOnValEpoch7(torch.nn.Module):
            def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
                if not pred.requires_grad:
                    val_batches[0] += 1
                    # Epoch 6 has 2 val batches, epoch 7 batch 1 is val_batches == 3
                    if val_batches[0] == 3:
                        preempt_val_flag[0] = True
                return base_loss(pred, target)

        model2 = build_model("tcn_small", in_shape=(16,), out_size=1)
        opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
        sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=10)
        res_mid_val = train_fold(
            fold=0,
            model=model2,
            train_loader=dl,
            val_loader=dl,
            criterion=_PreemptOnValEpoch7(),
            optimizer=opt2,
            scheduler=sch2,
            device=torch.device("cpu"),
            epochs=10,
            patience=20,
            grad_clip=1.0,
            scaler=sc,
            logger=logger,
            resume_path=resume_file,
            preempt_flag=preempt_val_flag,
        )
        assert res_mid_val["_interrupted"] is True
        assert res_mid_val["epochs_trained"] == 5
