"""
Unified dataset classes for surrogate models.

Provides:
- LSTMDataset: Phase 1 dataset for baseline LSTM
- HybridDataset: Phase 2/3 dataset with temporal + algebraic pathways
- DomainDataset: Phase 4 dataset for domain-specific models
- FederatedDataset: Phase 5/6 dataset with 6 decoder head groups
- create_surrogate_dataloaders: Convenience function for data loading
"""

from typing import Dict, List, Tuple, Optional, Any, Union
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd

from .normalizer import (
    ZScoreNormalizer,
    DeltaNormalizer,
    InputWhitener,
    DomainNormalizer,
    FederatedNormalizer,
    SurrogateNormalizer,
)
from .column_info import (
    build_column_info,
    build_domain_column_info,
    build_federated_column_info,
    identify_qflow_columns,
    get_column_cdu_indices,
)
from ..architecture.configs import (
    SurrogateConfig,
    LSTMConfig,
    DeepONetConfig,
    HybridDeepONetConfig,
    DomainDeepONetConfig,
    FederatedConfig,
    PhysicsInformedConfig,
)


class LSTMDataset(Dataset):
    """
    Dataset for Phase 1: Baseline LSTM surrogate model.
    
    Provides:
    - Concatenated input + output history as model input
    - Normalized delta targets for prediction
    - Last observed output for absolute reconstruction
    """
    
    def __init__(
        self,
        input_data: np.ndarray,
        output_data: np.ndarray,
        config: LSTMConfig,
        normalizer: SurrogateNormalizer,
        column_info: Dict[str, Any],
    ):
        self.config = config
        self.column_info = column_info
        self.normalizer = normalizer
        
        # Subsample data
        self.input_data = input_data[::config.subsample_factor].astype(np.float32)
        self.output_data = output_data[::config.subsample_factor].astype(np.float32)
        
        # Normalize data
        self.input_normalized = normalizer.input_normalizer.transform(
            self.input_data, column_info['input_cols']
        )
        self.output_normalized = normalizer.output_normalizer.transform(
            self.output_data, column_info['output_cols']
        )
        
        # Compute number of valid samples
        total_required = config.history_steps + config.prediction_steps
        self.n_samples = max(0, len(self.input_data) - total_required)
    
    def __len__(self) -> int:
        return self.n_samples
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        H = self.config.history_steps
        K = self.config.prediction_steps
        input_end = idx + H
        output_start = input_end
        output_end = output_start + K
        
        # Concatenated input + output history
        u_hist = self.input_normalized[idx:input_end]
        y_hist = self.output_normalized[idx:input_end]
        x = np.concatenate([u_hist, y_hist], axis=1)
        
        # Delta targets
        last_output = self.output_data[input_end - 1]
        future_output = self.output_data[output_start:output_end]
        
        # Normalize deltas
        output_cols = self.column_info['output_cols']
        y_delta = np.zeros_like(future_output)
        for i, col in enumerate(output_cols):
            scale = self.normalizer.delta_normalizer.get_scale(col)
            y_delta[:, i] = (future_output[:, i] - last_output[i]) / scale
        
        return {
            'x': torch.from_numpy(x).float(),
            'y': torch.from_numpy(y_delta).float(),
            'last_output': torch.from_numpy(last_output).float(),
            'future_output': torch.from_numpy(future_output).float(),
        }


class HybridDataset(Dataset):
    """
    Dataset for Phase 2/3: Hybrid DeepONet with temporal + algebraic pathways.
    """
    
    def __init__(
        self,
        input_data: np.ndarray,
        output_data: np.ndarray,
        config: Union[DeepONetConfig, HybridDeepONetConfig],
        input_normalizer: ZScoreNormalizer,
        output_normalizer: ZScoreNormalizer,
        delta_normalizer: DeltaNormalizer,
        input_whitener: Optional[InputWhitener],
        column_info: Dict[str, Any],
        qflow_indices: List[int],
        cdu_ids: Optional[List[int]] = None,
        is_train: bool = True,
    ):
        self.config = config
        self.column_info = column_info
        self.qflow_indices = qflow_indices
        self.cdu_ids = cdu_ids or config.cdu_ids
        self.num_cdus = len(self.cdu_ids)
        self.is_train = is_train
        
        self.algebraic_indices = column_info['algebraic_indices']
        self.temporal_indices = column_info['temporal_indices']
        
        self.algebraic_cdu_map = get_column_cdu_indices(
            column_info['algebraic_cols'], self.cdu_ids
        )
        self.temporal_cdu_map = get_column_cdu_indices(
            column_info['temporal_cols'], self.cdu_ids
        )
        
        # Subsample data
        self.input_data = input_data[::config.subsample_factor].astype(np.float32)
        self.output_data = output_data[::config.subsample_factor].astype(np.float32)
        
        self.input_normalizer = input_normalizer
        self.output_normalizer = output_normalizer
        self.delta_normalizer = delta_normalizer
        self.input_whitener = input_whitener
        
        # Normalize inputs
        self.input_normalized = input_normalizer.transform(
            self.input_data, column_info['input_cols']
        )
        
        # Apply whitening if enabled
        use_whitening = getattr(config, 'use_input_whitening', False)
        if input_whitener is not None and use_whitening:
            self.input_whitened = input_whitener.transform(self.input_normalized)
        else:
            self.input_whitened = self.input_normalized
        
        # Normalize outputs
        self.output_normalized = output_normalizer.transform(
            self.output_data, column_info['output_cols']
        )
        
        total_required = config.history_steps + config.prediction_steps
        self.n_samples = max(0, len(self.input_data) - total_required)
        
        self.algebraic_cdu_indices = torch.from_numpy(
            np.array(self.algebraic_cdu_map, dtype=np.int64)
        )
        self.temporal_cdu_indices = torch.from_numpy(
            np.array(self.temporal_cdu_map, dtype=np.int64)
        )
        
        if self.n_samples > 0:
            print(f"Dataset: {self.n_samples} samples | "
                  f"Algebraic: {len(self.algebraic_indices)} | "
                  f"Temporal: {len(self.temporal_indices)} | "
                  f"CDUs: {self.num_cdus}")
    
    def __len__(self) -> int:
        return self.n_samples
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        H = self.config.history_steps
        K = self.config.prediction_steps
        input_end = idx + H
        output_start = input_end
        output_end = output_start + K
        output_cols = self.column_info['output_cols']
        
        # Temporal pathway
        x_temporal = self.input_whitened[idx:input_end].copy()
        
        include_output_history = getattr(self.config, 'include_output_history', False)
        if include_output_history:
            output_history_steps = getattr(self.config, 'output_history_steps', H)
            out_hist_start = max(0, input_end - output_history_steps)
            x_output_hist = self.output_normalized[out_hist_start:input_end]
            
            if x_output_hist.shape[0] < H:
                pad_len = H - x_output_hist.shape[0]
                padding = np.zeros((pad_len, x_output_hist.shape[1]), dtype=np.float32)
                x_output_hist = np.concatenate([padding, x_output_hist], axis=0)
            elif x_output_hist.shape[0] > H:
                x_output_hist = x_output_hist[-H:]
            
            temporal_hist = x_output_hist[:, self.temporal_indices]
            x_temporal = np.concatenate([x_temporal, temporal_hist], axis=1)
        
        # Temporal targets
        last_temporal_output = self.output_data[input_end - 1, self.temporal_indices]
        last_temporal_normalized = self.output_normalized[input_end - 1, self.temporal_indices]
        future_temporal = self.output_data[output_start:output_end][:, self.temporal_indices]
        temporal_deltas = future_temporal - last_temporal_output
        
        y_temporal = np.zeros_like(temporal_deltas)
        temporal_cols = self.column_info['temporal_cols']
        for i, col in enumerate(temporal_cols):
            scale = self.delta_normalizer.get_scale(col)
            y_temporal[:, i] = temporal_deltas[:, i] / scale
        
        temporal_mean = np.zeros(len(self.temporal_indices), dtype=np.float32)
        for i, col in enumerate(temporal_cols):
            temporal_mean[i] = self.output_normalizer.stats[col]['mean']
        
        # Algebraic pathway
        qflow_future = self.input_normalized[output_start:output_end][:, self.qflow_indices]
        qflow_current = self.input_normalized[input_end - 1, self.qflow_indices]
        y_algebraic = self.output_normalized[output_start:output_end][:, self.algebraic_indices]
        
        return {
            'x_temporal': torch.from_numpy(x_temporal).float(),
            'y_temporal': torch.from_numpy(y_temporal).float(),
            'last_temporal_output': torch.from_numpy(last_temporal_output).float(),
            'last_temporal_normalized': torch.from_numpy(last_temporal_normalized).float(),
            'temporal_mean': torch.from_numpy(temporal_mean).float(),
            'temporal_cdu_indices': self.temporal_cdu_indices,
            'x_algebraic': torch.from_numpy(qflow_future).float(),
            'x_algebraic_current': torch.from_numpy(qflow_current).float(),
            'y_algebraic': torch.from_numpy(y_algebraic).float(),
            'algebraic_cdu_indices': self.algebraic_cdu_indices,
            'last_output_full': torch.from_numpy(self.output_data[input_end - 1]).float(),
            'future_output_full': torch.from_numpy(
                self.output_data[output_start:output_end]).float(),
        }


class DomainDataset(Dataset):
    """
    Dataset for Phase 4: Domain-specific DeepONet models.
    
    Handles delta prediction targets with normalization.
    Includes output history concatenated with input for the branch network.
    """
    
    def __init__(
        self,
        input_data: np.ndarray,
        output_data: np.ndarray,
        config: DomainDeepONetConfig,
        input_normalizer: ZScoreNormalizer,
        output_normalizer: ZScoreNormalizer,
        domain_normalizer: DomainNormalizer,
        input_cols: List[str],
        output_cols: List[str],
        column_info: Dict[str, Any],
        is_train: bool = True,
    ):
        self.config = config
        self.input_cols = input_cols
        self.output_cols = output_cols
        self.column_info = column_info
        self.is_train = is_train
        
        # Index mappings
        self.primary_indices = [
            i for i, c in enumerate(output_cols) 
            if c in column_info.get('primary_cols', [])
        ]
        self.secondary_indices = [
            i for i, c in enumerate(output_cols) 
            if c in column_info.get('secondary_cols', [])
        ]
        
        # Subsample data
        self.input_data = input_data[::config.subsample_factor].astype(np.float32)
        self.output_data = output_data[::config.subsample_factor].astype(np.float32)
        
        self.input_normalizer = input_normalizer
        self.output_normalizer = output_normalizer
        self.domain_normalizer = domain_normalizer
        
        # Normalize
        self.input_normalized = input_normalizer.transform(self.input_data, input_cols)
        self.output_normalized = output_normalizer.transform(self.output_data, output_cols)
        
        total_required = config.history_steps + config.prediction_steps
        self.n_samples = max(0, len(self.input_data) - total_required)
        
        if self.n_samples > 0:
            print(f"  {config.domain} dataset: {self.n_samples} samples "
                  f"({len(output_cols)} outputs, primary={len(self.primary_indices)}, "
                  f"secondary={len(self.secondary_indices)})")
    
    def __len__(self) -> int:
        return self.n_samples
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        H = self.config.history_steps
        K = self.config.prediction_steps
        input_end = idx + H
        output_start = input_end
        output_end = output_start + K
        
        # Input history (normalized)
        x_input = self.input_normalized[idx:input_end]
        
        # Include output history if configured
        if self.config.include_output_history:
            out_hist_start = max(0, input_end - self.config.output_history_steps)
            x_output_hist = self.output_normalized[out_hist_start:input_end]
            
            if x_output_hist.shape[0] < H:
                pad_len = H - x_output_hist.shape[0]
                padding = np.zeros((pad_len, x_output_hist.shape[1]), dtype=np.float32)
                x_output_hist = np.concatenate([padding, x_output_hist], axis=0)
            elif x_output_hist.shape[0] > H:
                x_output_hist = x_output_hist[-H:]
            
            x_combined = np.concatenate([x_input, x_output_hist], axis=1)
        else:
            x_combined = x_input
        
        # Last known values
        last_output = self.output_data[input_end - 1]
        
        # Future outputs (absolute)
        future_output = self.output_data[output_start:output_end]
        
        # Normalized delta targets
        future_3d = future_output[np.newaxis, :, :]
        last_2d = last_output[np.newaxis, :]
        y_normalized, _ = self.domain_normalizer.get_target(future_3d, last_2d, self.output_cols)
        y_normalized = y_normalized[0]
        
        return {
            'x': torch.from_numpy(x_combined).float(),
            'y': torch.from_numpy(y_normalized).float(),
            'last_output': torch.from_numpy(last_output).float(),
            'future_output': torch.from_numpy(future_output).float(),
        }


class FederatedDataset(Dataset):
    """
    Dataset for Phase 5/6: Federated DeepMMNet.
    
    Returns input history, output history (all dynamic), and per-group
    delta targets for each of the 6 decoder heads.
    
    Phase 6 addition: raw_inputs_last for physics constraints.
    """
    
    def __init__(
        self,
        input_data: np.ndarray,
        dynamic_output_data: np.ndarray,
        config: Union[FederatedConfig, PhysicsInformedConfig],
        normalizer: FederatedNormalizer,
        column_info: Dict[str, Any],
        include_raw_inputs: bool = False,
    ):
        self.config = config
        self.column_info = column_info
        self.normalizer = normalizer
        self.include_raw_inputs = include_raw_inputs
        
        # Subsample
        self.input_data = input_data[::config.subsample_factor].astype(np.float32)
        self.dynamic_data = dynamic_output_data[::config.subsample_factor].astype(np.float32)
        
        # Normalize inputs and dynamic outputs
        self.input_normalized = normalizer.input_normalizer.transform(
            self.input_data, column_info['input_cols']
        )
        self.dynamic_normalized = normalizer.output_normalizer.transform(
            self.dynamic_data, column_info['dynamic_cols']
        )
        
        # Index slices for each group
        self.temp_idx = column_info['temp_indices']
        self.flow_idx = column_info['flow_indices']
        self.pressure_idx = column_info['pressure_indices']
        self.flow_sec_idx = column_info['flow_sec_indices']
        self.pressure_sec_idx = column_info['pressure_sec_indices']
        self.power_idx = column_info['power_indices']
        
        total_required = config.history_steps + config.prediction_steps
        self.n_samples = max(0, len(self.input_data) - total_required)
    
    def __len__(self) -> int:
        return self.n_samples
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        H = self.config.history_steps
        K = self.config.prediction_steps
        input_end = idx + H
        output_start = input_end
        output_end = output_start + K
        
        # Encoder inputs
        u_hist = self.input_normalized[idx:input_end]
        y_hist = self.dynamic_normalized[idx:input_end]
        
        # Delta targets
        last_dynamic = self.dynamic_data[input_end - 1]
        future_dynamic = self.dynamic_data[output_start:output_end]
        
        # Compute normalized deltas for each group
        dynamic_cols = self.column_info['dynamic_cols']
        y_delta = np.zeros_like(future_dynamic)
        for i, col in enumerate(dynamic_cols):
            scale = self.normalizer.delta_normalizer.get_scale(col)
            y_delta[:, i] = (future_dynamic[:, i] - last_dynamic[i]) / scale
        
        # Split targets by group (6 heads)
        y_delta_T = y_delta[:, self.temp_idx]
        y_delta_V = y_delta[:, self.flow_idx]
        y_delta_p = y_delta[:, self.pressure_idx]
        y_delta_Vs = y_delta[:, self.flow_sec_idx]
        y_delta_ps = y_delta[:, self.pressure_sec_idx]
        y_delta_W = y_delta[:, self.power_idx]
        
        result = {
            'u_hist': torch.from_numpy(u_hist).float(),
            'y_hist': torch.from_numpy(y_hist).float(),
            'y_delta': torch.from_numpy(y_delta).float(),
            'y_delta_T': torch.from_numpy(y_delta_T).float(),
            'y_delta_V': torch.from_numpy(y_delta_V).float(),
            'y_delta_p': torch.from_numpy(y_delta_p).float(),
            'y_delta_Vs': torch.from_numpy(y_delta_Vs).float(),
            'y_delta_ps': torch.from_numpy(y_delta_ps).float(),
            'y_delta_W': torch.from_numpy(y_delta_W).float(),
            'last_dynamic': torch.from_numpy(last_dynamic).float(),
            'future_dynamic': torch.from_numpy(future_dynamic).float(),
        }
        
        # Phase 6: include raw inputs for physics constraints
        if self.include_raw_inputs:
            raw_inputs_last = self.input_data[input_end - 1]
            result['raw_inputs_last'] = torch.from_numpy(raw_inputs_last).float()
        
        return result


# ─────────────────────────────────────────────────────────────────────────────
# Dataloader factory functions
# ─────────────────────────────────────────────────────────────────────────────

def create_dataloaders_lstm(
    df: pd.DataFrame,
    column_info: Dict[str, Any],
    config: LSTMConfig,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader, SurrogateNormalizer]:
    """Create train/val/test dataloaders for Phase 1 LSTM."""
    input_cols = column_info['input_cols']
    output_cols = column_info['output_cols']
    
    input_data = df[input_cols].values.astype(np.float32)
    output_data = df[output_cols].values.astype(np.float32)
    
    n_total = len(input_data)
    train_end = int(n_total * config.train_ratio)
    val_end = int(n_total * (config.train_ratio + config.val_ratio))
    
    print(f"\nData split (contiguous temporal):")
    print(f"  Train: 0 → {train_end:,} ({train_end/n_total:.0%})")
    print(f"  Val:   {train_end:,} → {val_end:,} ({(val_end-train_end)/n_total:.0%})")
    print(f"  Test:  {val_end:,} → {n_total:,} ({(n_total-val_end)/n_total:.0%})")
    
    normalizer = SurrogateNormalizer(use_whitening=False, delta_scale_factor=10.0)
    normalizer.fit(
        input_data[:train_end], output_data[:train_end],
        input_cols, output_cols,
        temporal_cols=output_cols,
        subsample_factor=config.subsample_factor,
    )
    
    splits = [
        ('Train', 0, train_end),
        ('Val', train_end, val_end),
        ('Test', val_end, n_total),
    ]
    
    datasets = []
    for name, start, end in splits:
        ds = LSTMDataset(
            input_data[start:end], output_data[start:end],
            config, normalizer, column_info,
        )
        print(f"  {name} dataset: {len(ds)} samples")
        datasets.append(ds)
    
    train_loader = DataLoader(
        datasets[0], batch_size=config.batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=pin_memory, drop_last=True,
    )
    val_loader = DataLoader(
        datasets[1], batch_size=config.batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        datasets[2], batch_size=config.batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=pin_memory,
    )
    
    print(f"\nDataLoader sizes:")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches:   {len(val_loader)}")
    print(f"  Test batches:  {len(test_loader)}")
    
    return train_loader, val_loader, test_loader, normalizer

def create_dataloaders_hybrid(
    df: pd.DataFrame,
    column_info: Dict[str, Any],
    qflow_indices: List[int],
    config: Union[DeepONetConfig, HybridDeepONetConfig],
    num_workers: int = 4,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """Create train/val/test dataloaders for Phase 2/3 Hybrid DeepONet."""
    input_cols = column_info['input_cols']
    output_cols = column_info['output_cols']
    temporal_cols = column_info['temporal_cols']
    
    input_data = df[input_cols].values.astype(np.float32)
    output_data = df[output_cols].values.astype(np.float32)
    
    n_total = len(input_data)
    train_end = int(n_total * config.train_ratio)
    val_end = int(n_total * (config.train_ratio + config.val_ratio))
    
    train_input, train_output = input_data[:train_end], output_data[:train_end]
    val_input, val_output = input_data[train_end:val_end], output_data[train_end:val_end]
    test_input, test_output = input_data[val_end:], output_data[val_end:]
    
    print(f"\nData split (contiguous temporal):")
    print(f"  Train: 0 → {train_end:,} ({train_end/n_total:.0%})")
    print(f"  Val:   {train_end:,} → {val_end:,} ({(val_end-train_end)/n_total:.0%})")
    print(f"  Test:  {val_end:,} → {n_total:,} ({(n_total-val_end)/n_total:.0%})")
    
    # Fit normalizers on training data
    print("\nFitting normalizers...")
    input_normalizer = ZScoreNormalizer().fit(train_input, input_cols)
    output_normalizer = ZScoreNormalizer().fit(train_output, output_cols)
    
    temporal_indices = [output_cols.index(c) for c in temporal_cols]
    temporal_output_data = train_output[:, temporal_indices]
    delta_normalizer = DeltaNormalizer().fit(
        temporal_output_data, temporal_cols, config.subsample_factor
    )
    
    # Input whitening (if enabled)
    input_whitener = None
    use_whitening = getattr(config, 'use_input_whitening', False)
    if use_whitening:
        print("\nFitting input whitener...")
        train_input_normalized = input_normalizer.transform(train_input, input_cols)
        train_input_subsampled = train_input_normalized[::config.subsample_factor]
        whitening_components = getattr(config, 'whitening_components', 0.99)
        input_whitener = InputWhitener(whitening_components).fit(train_input_subsampled)
        column_info['whitened_n_inputs'] = input_whitener._n_components_out

    # Create datasets
    print("\nCreating datasets...")
    datasets = []
    for name, inp, out, is_train in [
        ('Train', train_input, train_output, True),
        ('Val', val_input, val_output, False),
        ('Test', test_input, test_output, False),
    ]:
        ds = HybridDataset(
            inp, out, config,
            input_normalizer, output_normalizer, delta_normalizer, input_whitener,
            column_info, qflow_indices,
            cdu_ids=config.cdu_ids,
            is_train=is_train,
        )
        datasets.append(ds)
    
    train_loader = DataLoader(
        datasets[0], batch_size=config.batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=pin_memory, drop_last=True,
    )
    val_loader = DataLoader(
        datasets[1], batch_size=config.batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        datasets[2], batch_size=config.batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=pin_memory,
    )
    
    normalizers = {
        'input': input_normalizer,
        'output': output_normalizer,
        'delta': delta_normalizer,
        'whitener': input_whitener,
    }
    
    print(f"\nDataLoader sizes:")
    print(f"  Train: {len(train_loader)} batches")
    print(f"  Val:   {len(val_loader)} batches")
    print(f"  Test:  {len(test_loader)} batches")
    
    return train_loader, val_loader, test_loader, normalizers


def create_dataloaders_domain(
    df: pd.DataFrame,
    input_cols: List[str],
    output_cols: List[str],
    column_info: Dict[str, Any],
    config: DomainDeepONetConfig,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """Create train/val/test dataloaders for Phase 4 Domain-specific DeepONet."""
    input_data = df[input_cols].values.astype(np.float32)
    output_data = df[output_cols].values.astype(np.float32)
    
    n_total = len(input_data)
    train_end = int(n_total * config.train_ratio)
    val_end = int(n_total * (config.train_ratio + config.val_ratio))
    
    train_input, train_output = input_data[:train_end], output_data[:train_end]
    val_input, val_output = input_data[train_end:val_end], output_data[train_end:val_end]
    test_input, test_output = input_data[val_end:], output_data[val_end:]
    
    print(f"\n  {config.domain} data splits: train={len(train_input):,}, "
          f"val={len(val_input):,}, test={len(test_input):,}")
    
    # Fit normalizers on training data
    input_normalizer = ZScoreNormalizer().fit(train_input, input_cols)
    output_normalizer = ZScoreNormalizer().fit(train_output, output_cols)
    domain_normalizer = DomainNormalizer(
        subsample_factor=config.subsample_factor
    ).fit(train_output, output_cols)
    domain_normalizer.delta.print_stats(output_cols)
    
    # Create datasets
    train_dataset = DomainDataset(
        train_input, train_output, config,
        input_normalizer, output_normalizer, domain_normalizer,
        input_cols, output_cols, column_info, is_train=True
    )
    val_dataset = DomainDataset(
        val_input, val_output, config,
        input_normalizer, output_normalizer, domain_normalizer,
        input_cols, output_cols, column_info, is_train=False
    )
    test_dataset = DomainDataset(
        test_input, test_output, config,
        input_normalizer, output_normalizer, domain_normalizer,
        input_cols, output_cols, column_info, is_train=False
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=pin_memory, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config.batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )
    
    normalizers = {
        'input': input_normalizer,
        'output': output_normalizer,
        'domain': domain_normalizer,
    }
    
    print(f"  DataLoader sizes: train={len(train_loader)}, "
          f"val={len(val_loader)}, test={len(test_loader)} batches")
    
    return train_loader, val_loader, test_loader, normalizers


def create_dataloaders_federated(
    df: pd.DataFrame,
    column_info: Dict[str, Any],
    config: Union[FederatedConfig, PhysicsInformedConfig],
    num_workers: int = 4,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader, FederatedNormalizer]:
    """Create train/val/test dataloaders for Phase 5/6 Federated DeepMMNet."""
    input_cols = column_info['input_cols']
    dynamic_cols = column_info['dynamic_cols']
    
    input_data = df[input_cols].values.astype(np.float32)
    dynamic_data = df[dynamic_cols].values.astype(np.float32)
    
    n_total = len(input_data)
    train_end = int(n_total * config.train_ratio)
    val_end = int(n_total * (config.train_ratio + config.val_ratio))
    
    print(f"\nData split (contiguous):")
    print(f"  Train: 0 → {train_end:,} ({train_end/n_total:.0%})")
    print(f"  Val:   {train_end:,} → {val_end:,} ({(val_end-train_end)/n_total:.0%})")
    print(f"  Test:  {val_end:,} → {n_total:,} ({(n_total-val_end)/n_total:.0%})")
    
    # Fit normalizers on training data
    normalizer = FederatedNormalizer(subsample_factor=config.subsample_factor)
    normalizer.fit(
        input_data[:train_end], dynamic_data[:train_end],
        input_cols, dynamic_cols
    )
    
    # Determine if we need raw inputs (Phase 6)
    include_raw_inputs = isinstance(config, PhysicsInformedConfig)
    
    # Create datasets
    splits = [
        ('Train', 0, train_end),
        ('Val', train_end, val_end),
        ('Test', val_end, n_total),
    ]
    
    datasets = []
    for name, start, end in splits:
        ds = FederatedDataset(
            input_data[start:end], dynamic_data[start:end],
            config, normalizer, column_info,
            include_raw_inputs=include_raw_inputs,
        )
        print(f"  {name} dataset: {len(ds)} samples")
        datasets.append(ds)
    
    train_loader = DataLoader(
        datasets[0], batch_size=config.batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=pin_memory, drop_last=True,
    )
    val_loader = DataLoader(
        datasets[1], batch_size=config.batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        datasets[2], batch_size=config.batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=pin_memory,
    )
    
    print(f"\nDataLoader sizes:")
    print(f"  Train: {len(train_loader)} batches")
    print(f"  Val:   {len(val_loader)} batches")
    print(f"  Test:  {len(test_loader)} batches")
    
    return train_loader, val_loader, test_loader, normalizer


def create_surrogate_dataloaders(
    df: pd.DataFrame,
    config: SurrogateConfig,
    column_info: Optional[Dict[str, Any]] = None,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader, Any]:
    """
    Unified factory function to create dataloaders for any phase.
    
    Automatically detects the phase from config type and creates
    the appropriate dataset and dataloaders.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe with all columns
    config : SurrogateConfig
        Configuration (LSTMConfig, DeepONetConfig, HybridDeepONetConfig,
        DomainDeepONetConfig, FederatedConfig, or PhysicsInformedConfig)
    column_info : Dict[str, Any], optional
        Column information (built from df if not provided)
    num_workers : int
        Number of dataloader workers
    pin_memory : bool
        Whether to pin memory for GPU transfer
        
    Returns
    -------
    Tuple[DataLoader, DataLoader, DataLoader, Any]
        Train, validation, test dataloaders and normalizer(s)
    """
    # Phase 5/6: Federated
    if isinstance(config, (FederatedConfig, PhysicsInformedConfig)):
        if column_info is None:
            column_info = build_federated_column_info(df, config)
        return create_dataloaders_federated(
            df, column_info, config, num_workers, pin_memory
        )
    
    # Phase 4: Domain-specific
    if isinstance(config, DomainDeepONetConfig):
        if column_info is None:
            input_cols, output_cols, column_info = build_domain_column_info(df, config)
        else:
            input_cols = column_info.get('input_cols', [])
            output_cols = column_info.get('output_cols', [])
        return create_dataloaders_domain(
            df, input_cols, output_cols, column_info, config, num_workers, pin_memory
        )
    
    # Phase 2/3: Hybrid DeepONet
    if isinstance(config, (DeepONetConfig, HybridDeepONetConfig)):
        if column_info is None:
            column_info = build_column_info(df, config)
        qflow_indices = identify_qflow_columns(column_info['input_cols'], config)
        return create_dataloaders_hybrid(
            df, column_info, qflow_indices, config, num_workers, pin_memory
        )
    
    # Phase 1: LSTM (or base config)
    if column_info is None:
        column_info = build_column_info(df, config)
    
    if isinstance(config, LSTMConfig):
        return create_dataloaders_lstm(
            df, column_info, config, num_workers, pin_memory
        )
    
    # Default: treat base SurrogateConfig as LSTM-style
    lstm_config = LSTMConfig(
        system_name=config.system_name,
        num_cdus=config.num_cdus,
        history_steps=config.history_steps,
        prediction_steps=config.prediction_steps,
        subsample_factor=config.subsample_factor,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        batch_size=config.batch_size,
    )
    return create_dataloaders_lstm(
        df, column_info, lstm_config, num_workers, pin_memory
    )


__all__ = [
    'LSTMDataset',
    'HybridDataset',
    'DomainDataset',
    'FederatedDataset',
    'create_dataloaders_lstm',
    'create_dataloaders_hybrid',
    'create_dataloaders_domain',
    'create_dataloaders_federated',
    'create_surrogate_dataloaders',
]