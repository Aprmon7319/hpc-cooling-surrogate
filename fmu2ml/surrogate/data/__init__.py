"""
Data processing utilities for surrogate models.

Provides datasets, normalizers, and column information builders
for all surrogate model phases (1-6).
"""

from .column_info import (
    build_column_info,
    build_domain_column_info,
    build_federated_column_info,
    identify_qflow_columns,
    build_cdu_column_mapping,
    get_column_cdu_indices,
    get_system_column_info,
)

from .normalizer import (
    ZScoreNormalizer,
    DeltaNormalizer,
    InputWhitener,
    DomainNormalizer,
    FederatedNormalizer,
    SurrogateNormalizer,
)

from .dataset import (
    LSTMDataset,
    HybridDataset,
    DomainDataset,
    FederatedDataset,
    create_dataloaders_lstm,
    create_dataloaders_hybrid,
    create_dataloaders_domain,
    create_dataloaders_federated,
    create_surrogate_dataloaders,
    measure_dominant_cycle,
    suggest_chunk_size,
    chunk_shuffled_ranges,
    build_split_arrays,
    concat_train_arrays,
    print_split_report,
)


__all__ = [
    # Column info
    'build_column_info',
    'build_domain_column_info',
    'build_federated_column_info',
    'identify_qflow_columns',
    'build_cdu_column_mapping',
    'get_column_cdu_indices',
    'get_system_column_info',
    # Normalizers
    'ZScoreNormalizer',
    'DeltaNormalizer',
    'InputWhitener',
    'DomainNormalizer',
    'FederatedNormalizer',
    'SurrogateNormalizer',
    # Datasets
    'LSTMDataset',
    'HybridDataset',
    'DomainDataset',
    'FederatedDataset',
    # Dataloader factories
    'create_dataloaders_lstm',
    'create_dataloaders_hybrid',
    'create_dataloaders_domain',
    'create_dataloaders_federated',
    'create_surrogate_dataloaders',
    # Split strategy
    'measure_dominant_cycle',
    'suggest_chunk_size',
    'chunk_shuffled_ranges',
    'build_split_arrays',
    'concat_train_arrays',
    'print_split_report',
]