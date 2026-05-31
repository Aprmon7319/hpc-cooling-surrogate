"""
Unified configuration dataclasses for surrogate models.

Provides:
- SurrogateConfig: Base configuration with system-aware defaults
- LSTMConfig: Phase 1 baseline LSTM configuration
- DeepONetConfig: Phase 2 basic DeepONet configuration  
- HybridDeepONetConfig: Phase 3 hybrid DeepONet configuration
- DomainDeepONetConfig: Phase 4 domain-specific DeepONet configuration
- FederatedConfig: Phase 5 federated DeepMMNet configuration
- PhysicsInformedConfig: Phase 6 physics-informed configuration
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Literal, Tuple
from enum import Enum


class OutputType(Enum):
    """Classification of output variables."""
    TEMPORAL = "temporal"      # Dynamic variables with memory (T, V_flow)
    ALGEBRAIC = "algebraic"    # Near-instantaneous variables (p_drop, W_pump)


class SystemName(Enum):
    """Supported HPC system names."""
    SUMMIT = "summit"
    LASSEN = "lassen"
    MARCONI100 = "marconi100"


class DomainType(Enum):
    """Domain types for Phase 4."""
    TEMPERATURE = "temperature"
    FLOW = "flow"
    PRESSURE = "pressure"
    POWER = "power"


# Default system configurations (fallback if RAPS not available)
SYSTEM_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "summit": {
        "NUM_CDUS": 257,
        "RACKS_PER_CDU": 1,
        "NODES_PER_RACK": 18,
        "MIN_POWER": 13.8226,
        "MAX_POWER": 49.3232,
    },
    "lassen": {
        "NUM_CDUS": 44,
        "RACKS_PER_CDU": 1,
        "NODES_PER_RACK": 18,
        "MIN_POWER": 10.86,
        "MAX_POWER": 34.43,
    },
    "marconi100": {
        "NUM_CDUS": 49,
        "RACKS_PER_CDU": 1,
        "NODES_PER_RACK": 20,
        "MIN_POWER": 0,
        "MAX_POWER": 50,
    },
}

# Default column naming patterns
DEFAULT_INPUT_PATTERNS: Dict[str, str] = {
    "T_Air": "T_Air",
    "Q_flow": "Q_flow",
    "T_ext": "T_ext",
}

DEFAULT_OUTPUT_PATTERNS: Dict[str, str] = {
    "T_prim_s": "T_prim_s",
    "T_sec_s": "T_sec_s",
    "T_prim_r": "T_prim_r",
    "T_sec_r": "T_sec_r",
    "p_prim_s": "p_prim_s_psig",
    "p_prim_r": "p_prim_r_psig",
    "p_sec_s": "p_sec_s_psig",
    "p_sec_r": "p_sec_r_psig",
    "V_flow_prim": "V_flow_prim_GPM",
    "V_flow_sec": "V_flow_sec_GPM",
    "W_flow": "W_flow_CDUP_kW",
}

# Classification of outputs as temporal vs algebraic
OUTPUT_CLASSIFICATION: Dict[str, OutputType] = {
    "T_prim_s": OutputType.TEMPORAL,
    "T_sec_s": OutputType.TEMPORAL,
    "T_prim_r": OutputType.TEMPORAL,
    "T_sec_r": OutputType.TEMPORAL,
    "V_flow_prim": OutputType.TEMPORAL,
    "V_flow_sec": OutputType.ALGEBRAIC,
    "p_prim_s": OutputType.ALGEBRAIC,
    "p_prim_r": OutputType.ALGEBRAIC,
    "p_sec_s": OutputType.ALGEBRAIC,
    "p_sec_r": OutputType.ALGEBRAIC,
    "W_flow": OutputType.ALGEBRAIC,
}

# Domain-specific output groupings for Phase 4
DOMAIN_OUTPUTS: Dict[str, List[str]] = {
    "temperature": ["T_prim_s", "T_sec_s", "T_prim_r", "T_sec_r"],
    "flow": ["V_flow_prim", "V_flow_sec"],
    "pressure": ["p_prim_s", "p_prim_r", "p_sec_s", "p_sec_r"],
    "power": ["W_flow"],
}

# Federated head groupings for Phase 5/6
FEDERATED_HEAD_OUTPUTS: Dict[str, List[str]] = {
    "G_T": ["T_prim_s", "T_sec_s", "T_prim_r", "T_sec_r"], # Temperature head (standard)
    "G_V": ["V_flow_prim"],                            # Primary flow head (standard)
    "G_p": ["p_prim_s", "p_prim_r"],                   # Primary pressure head (standard)
    "G_Vs": ["V_flow_sec"],                            # Secondary flow head (skip)
    "G_ps": ["p_sec_s", "p_sec_r"],                    # Secondary pressure head (skip)
    "G_W": ["W_flow"],                                 # Power head (skip)
}

# Head types for Phase 5/6
HEAD_TYPES: Dict[str, str] = {
    "G_T": "standard",
    "G_V": "standard",
    "G_p": "standard",
    "G_Vs": "skip",
    "G_ps": "skip",
    "G_W": "skip",
}


def _get_system_num_cdus(system_name: str) -> int:
    """Get NUM_CDUS for a system, trying RAPS first then fallback."""
    try:
        from raps.config import ConfigManager
        config_manager = ConfigManager(system_name=system_name)
        raps_config = config_manager.get_config()
        return raps_config.get('NUM_CDUS', SYSTEM_DEFAULTS.get(system_name, {}).get('NUM_CDUS', 49))
    except (ImportError, FileNotFoundError, Exception):
        return SYSTEM_DEFAULTS.get(system_name, {}).get('NUM_CDUS', 49)


@dataclass
class SurrogateConfig:
    """
    Base configuration for all surrogate models.
    
    Attributes
    ----------
    system_name : str
        HPC system name ('summit', 'lassen', 'marconi100')
    num_cdus : int
        Number of CDUs in the system (auto-detected from system_name if not provided)
    cdu_ids : List[int]
        List of CDU indices (auto-generated from num_cdus if not provided)
    
    history_steps : int
        Number of historical time steps for input sequence
    prediction_steps : int
        Number of future time steps to predict
    subsample_factor : int
        Factor to subsample time series data
    
    train_ratio : float
        Fraction of data for training
    val_ratio : float
        Fraction of data for validation
    batch_size : int
        Training batch size
    
    time_col : str
        Name of timestamp column in data
    input_patterns : Dict[str, str]
        Column name patterns for inputs (with {} placeholder for CDU ID)
    output_patterns : Dict[str, str]
        Column name patterns for outputs (with {} placeholder for CDU ID)
    """
    
    # System configuration
    system_name: str = "marconi100"
    num_cdus: Optional[int] = None
    cdu_ids: Optional[List[int]] = None
    
    # Sequence configuration
    history_steps: int = 40
    prediction_steps: int = 20
    subsample_factor: int = 10
    
    # Data split configuration
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    # test_ratio is implicitly 1 - train_ratio - val_ratio

    # Split strategy: "contiguous" (legacy temporal prefix split) or
    # "chunk_shuffled" (regime-balanced chunk-shuffled split). With
    # chunk_shuffled, chunk_size="auto" derives the size from a constraint
    # solver + measured operational cycle (see data.dataset.suggest_chunk_size);
    # an explicit int overrides but is still validated against the same checks.
    split_strategy: str = "chunk_shuffled"
    chunk_size: Any = "auto"
    min_windows_per_chunk: int = 15   # statistical floor per chunk
    min_chunks_per_split: int = 3     # regime-diversity floor for val/test
    coverage_factor: float = 1.0      # chunk should span >= this many full cycles
    split_seed: int = 42

    # Training configuration
    batch_size: int = 64
    num_workers: int = 4
    pin_memory: bool = True
    gradient_clip: float = 1.0
    
    # Column configuration
    time_col: str = "time"
    input_patterns: Dict[str, str] = field(default_factory=lambda: DEFAULT_INPUT_PATTERNS.copy())
    output_patterns: Dict[str, str] = field(default_factory=lambda: DEFAULT_OUTPUT_PATTERNS.copy())
    output_names: Optional[List[str]] = None
    
    # Data source (optional)
    doi: Optional[str] = None
    data_name: Optional[str] = None
    
    def __post_init__(self):
        """Validate and auto-calculate dimensions."""
        # Auto-detect num_cdus from system if not provided
        if self.num_cdus is None:
            self.num_cdus = _get_system_num_cdus(self.system_name)
        
        # Auto-generate CDU IDs if not provided
        if self.cdu_ids is None:
            self.cdu_ids = list(range(self.num_cdus))
        
        # Auto-generate output names if not provided
        if self.output_names is None:
            self.output_names = list(self.output_patterns.keys())
        
        # Validation
        assert self.num_cdus > 0, "num_cdus must be positive"
        assert self.history_steps > 0, "history_steps must be positive"
        assert self.prediction_steps > 0, "prediction_steps must be positive"
        assert self.subsample_factor >= 1, "subsample_factor must be >= 1"
        assert 0 < self.train_ratio < 1, "train_ratio must be in (0, 1)"
        assert 0 < self.val_ratio < 1, "val_ratio must be in (0, 1)"
        assert self.train_ratio + self.val_ratio < 1, "train_ratio + val_ratio must be < 1"
        assert self.split_strategy in ("contiguous", "chunk_shuffled"), \
            "split_strategy must be 'contiguous' or 'chunk_shuffled'"
        assert self.min_windows_per_chunk >= 1, "min_windows_per_chunk must be >= 1"
        assert self.min_chunks_per_split >= 1, "min_chunks_per_split must be >= 1"
        assert self.coverage_factor > 0, "coverage_factor must be positive"
        assert self.chunk_size == "auto" or (
            isinstance(self.chunk_size, int) and self.chunk_size > 0
        ), "chunk_size must be 'auto' or a positive int"
    
    def __getattr__(self, name: str) -> Any:
        """
        Auto-resolve UPPER_CASE attribute access to snake_case fields.

        This allows notebook-style access patterns like ``config.LEARNING_RATE``
        to transparently resolve to ``config.learning_rate``, maintaining
        backward compatibility with the canonical development notebooks.
        """
        # Only attempt conversion for ALL_UPPER names (with optional digits)
        if name.isupper() or (name.replace('_', '').replace('0', '').replace('1', '').replace('2', '').replace('3', '').replace('4', '').replace('5', '').replace('6', '').replace('7', '').replace('8', '').replace('9', '').isupper() and '_' in name):
            snake = name.lower()
            # Use object.__getattribute__ to avoid recursion
            try:
                return object.__getattribute__(self, snake)
            except AttributeError:
                pass
        raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")

    @property
    def test_ratio(self) -> float:
        """Compute test ratio from train and val ratios."""
        return 1.0 - self.train_ratio - self.val_ratio
    
    @property
    def n_inputs_per_cdu(self) -> int:
        """Number of input features per CDU (excluding global features)."""
        return len([k for k in self.input_patterns.keys() if k != 'T_ext'])
    
    @property
    def n_outputs_per_cdu(self) -> int:
        """Number of output features per CDU."""
        return len(self.output_patterns)
    
    @property
    def total_outputs(self) -> int:
        """Total number of output features across all CDUs."""
        return self.num_cdus * self.n_outputs_per_cdu
    
    def get_output_type(self, col_name: str) -> OutputType:
        """
        Classify an output column as temporal or algebraic.
        
        Parameters
        ----------
        col_name : str
            Column name to classify
            
        Returns
        -------
        OutputType
            Classification of the output type
        """
        for output_name, output_type in OUTPUT_CLASSIFICATION.items():
            if output_name.lower() in col_name.lower():
                return output_type
        # Default to temporal for unknown columns
        return OutputType.TEMPORAL
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            'system_name': self.system_name,
            'num_cdus': self.num_cdus,
            'cdu_ids': self.cdu_ids,
            'history_steps': self.history_steps,
            'prediction_steps': self.prediction_steps,
            'subsample_factor': self.subsample_factor,
            'train_ratio': self.train_ratio,
            'val_ratio': self.val_ratio,
            'batch_size': self.batch_size,
            'time_col': self.time_col,
            'input_patterns': self.input_patterns,
            'output_patterns': self.output_patterns,
            'output_names': self.output_names,
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'SurrogateConfig':
        """Create config from dictionary."""
        return cls(**{k: v for k, v in config_dict.items() if k in cls.__dataclass_fields__})
    
    @classmethod
    def from_system(cls, system_name: str, **kwargs) -> 'SurrogateConfig':
        """
        Create config with system-specific defaults.
        
        Parameters
        ----------
        system_name : str
            HPC system name ('summit', 'lassen', 'marconi100')
        **kwargs
            Additional config overrides
            
        Returns
        -------
        SurrogateConfig
            Configuration with system defaults
        """
        return cls(system_name=system_name, **kwargs)


@dataclass
class LSTMConfig(SurrogateConfig):
    """
    Configuration for Phase 1: Baseline LSTM model.
    
    Additional Attributes
    ---------------------
    lstm_hidden_size : int
        Hidden dimension of LSTM layers
    lstm_num_layers : int
        Number of LSTM layers
    attention_heads : int
        Number of attention heads for temporal attention
    dropout : float
        Dropout rate
    decoder_hidden_sizes : List[int]
        Hidden layer sizes for decoder MLP
    """
    
    # LSTM architecture
    lstm_hidden_size: int = 256
    lstm_num_layers: int = 2
    lstm_dropout: float = 0.1
    
    # Attention
    attention_heads: int = 4
    attention_dropout: float = 0.1
    
    # Decoder
    decoder_hidden_sizes: List[int] = field(default_factory=lambda: [512, 256])
    decoder_dropout: float = 0.1
    
    # Training
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    max_epochs: int = 100
    patience: int = 15
    
    def __post_init__(self):
        super().__post_init__()
        assert self.lstm_hidden_size > 0, "lstm_hidden_size must be positive"
        assert self.lstm_num_layers > 0, "lstm_num_layers must be positive"


@dataclass
class DeepONetConfig(SurrogateConfig):
    """
    Configuration for Phase 2: Basic DeepONet model.
    
    Additional Attributes
    ---------------------
    branch_lstm_hidden : int
        Hidden size for branch network LSTM
    branch_lstm_layers : int
        Number of LSTM layers in branch network
    trunk_n_fourier : int
        Number of Fourier features in trunk network
    trunk_hidden_sizes : List[int]
        Hidden layer sizes for trunk MLP
    basis_dim : int
        Dimension of basis functions (branch and trunk output dim)
    use_input_whitening : bool
        Whether to apply PCA whitening to inputs
    whitening_components : float
        Fraction of variance to retain in PCA (0-1)
    include_output_history : bool
        Whether to include output history in branch input
    output_history_steps : int
        Number of output history steps to include
    algebraic_primary_input : str
        Primary input column pattern for algebraic pathway (e.g., 'q_flow')
    """
    
    # Branch network (LSTM)
    branch_lstm_hidden: int = 256
    branch_lstm_layers: int = 2
    branch_lstm_dropout: float = 0.1
    branch_mlp_hidden: List[int] = field(default_factory=lambda: [256, 128])
    
    # Trunk network (Fourier features)
    trunk_n_fourier: int = 16
    trunk_hidden_sizes: List[int] = field(default_factory=lambda: [128, 128])
    
    # Basis dimension
    basis_dim: int = 64
    
    # Input preprocessing
    use_input_whitening: bool = True
    whitening_components: float = 0.99
    
    # Output history
    include_output_history: bool = True
    output_history_steps: int = 40  # Same as history_steps by default
    
    # Algebraic pathway
    algebraic_primary_input: str = "Q_flow"
    algebraic_mlp_hidden: List[int] = field(default_factory=lambda: [128, 64])
    
    # Skip connection
    use_skip_connection: bool = True
    
    # Training
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    max_epochs: int = 100
    patience: int = 15
    
    def __post_init__(self):
        super().__post_init__()
        if self.output_history_steps is None:
            self.output_history_steps = self.history_steps
        assert self.branch_lstm_hidden > 0, "branch_lstm_hidden must be positive"
        assert self.basis_dim > 0, "basis_dim must be positive"
        assert 0 < self.whitening_components <= 1, "whitening_components must be in (0, 1]"


@dataclass
class HybridDeepONetConfig(DeepONetConfig):
    """
    Configuration for Phase 3: Hybrid DeepONet with temporal + algebraic pathways.

    Additional Attributes
    ---------------------
    use_cdu_embedding : bool
        Whether to use CDU embeddings for per-CDU adaptation
    cdu_embedding_dim : int
        Dimension of CDU embeddings
    temporal_loss_type : str
        Loss function for temporal pathway ('huber', 'mse', 'mae')
    temporal_huber_delta : float
        Delta parameter for Huber loss
    variance_loss_weight : float
        Weight for variance matching loss
    algebraic_loss_weight : float
        Weight for algebraic pathway loss relative to temporal
    use_drift_correction : bool
        Whether to apply drift correction for temporal outputs
    algebraic_output_types : List[str]
        Output type name substrings that are classified as ALGEBRAIC.
        Defaults to Phase 3 original: only secondary pressures.
    """

    # CDU embeddings
    use_cdu_embedding: bool = True
    cdu_embedding_dim: int = 16

    # Hybrid loss configuration
    temporal_loss_type: Literal['huber', 'mse', 'mae'] = 'huber'
    temporal_huber_delta: float = 1.0
    variance_loss_weight: float = 0.1
    algebraic_loss_weight: float = 1.0
    alpha_reg_weight: float = 0.01

    # Drift correction
    use_drift_correction: bool = True

    # Enhanced decoder
    temporal_decoder_hidden: List[int] = field(default_factory=lambda: [256, 128])
    algebraic_decoder_hidden: List[int] = field(default_factory=lambda: [128, 64])

    # Phase 3 algebraic output classification: only secondary pressures are algebraic
    algebraic_output_types: List[str] = field(default_factory=lambda: ['p_sec_s', 'p_sec_r'])

    def __post_init__(self):
        super().__post_init__()
        if self.use_cdu_embedding:
            assert self.cdu_embedding_dim > 0, "cdu_embedding_dim must be positive"

    def get_output_type(self, col_name: str) -> 'OutputType':
        """Override: only columns matching algebraic_output_types are ALGEBRAIC."""
        col_lower = col_name.lower()
        for alg_type in self.algebraic_output_types:
            if alg_type.lower() in col_lower:
                return OutputType.ALGEBRAIC
        return OutputType.TEMPORAL


@dataclass
class DomainDeepONetConfig(SurrogateConfig):
    """
    Configuration for Phase 4: Domain-specific DeepONet model.
    
    Each domain (temperature, flow, pressure, power) has its own expert DeepONet.
    
    Additional Attributes
    ---------------------
    domain : str
        Domain type ('temperature', 'flow', 'pressure', 'power')
    domain_outputs : List[str]
        Output variable names for this domain
    branch_lstm_hidden : int
        Hidden size for branch network LSTM
    branch_lstm_layers : int
        Number of LSTM layers in branch network
    trunk_n_fourier : int
        Number of Fourier features in trunk network
    basis_dim : int
        Dimension of basis functions
    include_output_history : bool
        Whether to include output history in branch input
    """
    
    # Domain specification
    domain: str = "temperature"
    domain_outputs: Optional[List[str]] = None
    
    # Branch network (LSTM)
    branch_lstm_hidden: int = 256
    branch_lstm_layers: int = 2
    branch_lstm_dropout: float = 0.1
    branch_mlp_hidden: List[int] = field(default_factory=lambda: [256, 128])
    
    # Trunk network (Fourier features)
    trunk_n_fourier: int = 16
    trunk_hidden_sizes: List[int] = field(default_factory=lambda: [128, 128])
    
    # Basis dimension
    basis_dim: int = 64
    
    # Output history
    include_output_history: bool = True
    output_history_steps: int = 40
    
    # Training
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    max_epochs: int = 100
    patience: int = 15
    
    def __post_init__(self):
        super().__post_init__()
        # Set domain outputs if not provided
        if self.domain_outputs is None:
            self.domain_outputs = DOMAIN_OUTPUTS.get(self.domain, [])
        assert self.domain in DOMAIN_OUTPUTS, f"Unknown domain: {self.domain}"
        assert self.branch_lstm_hidden > 0, "branch_lstm_hidden must be positive"
        assert self.basis_dim > 0, "basis_dim must be positive"
    
    @classmethod
    def for_domain(cls, domain: str, **kwargs) -> 'DomainDeepONetConfig':
        """
        Create config for a specific domain.
        
        Parameters
        ----------
        domain : str
            Domain type ('temperature', 'flow', 'pressure', 'power')
        **kwargs
            Additional config overrides
            
        Returns
        -------
        DomainDeepONetConfig
            Configuration for the specified domain
        """
        return cls(domain=domain, domain_outputs=DOMAIN_OUTPUTS[domain], **kwargs)


@dataclass
class FederatedConfig(SurrogateConfig):
    """
    Configuration for Phase 5: Federated DeepMMNet model.
    
    Shared encoder with 6 decoder heads for different output groups.
    
    Additional Attributes
    ---------------------
    u_branch_lstm_hidden : int
        Hidden size for u-branch (input) LSTM
    y_branch_lstm_hidden : int
        Hidden size for y-branch (output history) LSTM
    trunk_n_fourier : int
        Number of Fourier features in trunk network
    basis_dim : int
        Dimension of basis functions (shared across heads)
    head_hidden_sizes : Dict[str, List[int]]
        Hidden layer sizes for each decoder head
    head_outputs : Dict[str, List[str]]
        Output variable names for each decoder head
    """
    
    # U-branch (input history encoder)
    u_branch_lstm_hidden: int = 256
    u_branch_lstm_layers: int = 2
    u_branch_lstm_dropout: float = 0.1
    
    # Y-branch (output history encoder)
    y_branch_lstm_hidden: int = 256
    y_branch_lstm_layers: int = 2
    y_branch_lstm_dropout: float = 0.1
    
    # Trunk network (Fourier features)
    trunk_n_fourier: int = 16
    trunk_hidden_sizes: List[int] = field(default_factory=lambda: [128, 128])
    
    # Basis dimension (shared across all heads)
    basis_dim: int = 64
    
    # Decoder heads
    head_hidden_sizes: Dict[str, List[int]] = field(default_factory=lambda: {
        'G_T': [256, 128],
        'G_V': [128, 64],
        'G_p': [128, 64],
        'G_Vs': [128, 64],
        'G_ps': [128, 64],
        'G_W': [128, 64],
    })
    
    # Head output groupings
    head_outputs: Dict[str, List[str]] = field(default_factory=lambda: FEDERATED_HEAD_OUTPUTS.copy())
    
    # Head types (standard vs skip)
    head_types: Dict[str, str] = field(default_factory=lambda: HEAD_TYPES.copy())
    
    # Training
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    max_epochs: int = 100
    patience: int = 15
    phase1_epochs: int = 50
    phase2_epochs: int = 100
    phase2_head_lr_scale: float = 0.1

    # Loss configuration
    loss_type: Literal['huber', 'mse', 'mae'] = 'huber'
    huber_delta: float = 0.5
    
    # Loss weights per head
    head_loss_weights: Dict[str, float] = field(default_factory=lambda: {
        'G_T': 1.0,
        'G_V': 1.0,
        'G_p': 1.0,
        'G_Vs': 1.0,
        'G_ps': 1.0,
        'G_W': 1.0,
    })
    
    def __post_init__(self):
        super().__post_init__()
        assert self.u_branch_lstm_hidden > 0, "u_branch_lstm_hidden must be positive"
        assert self.y_branch_lstm_hidden > 0, "y_branch_lstm_hidden must be positive"
        assert self.basis_dim > 0, "basis_dim must be positive"
    
    @property
    def all_dynamic_outputs(self) -> List[str]:
        """Get all dynamic output variable names across all heads."""
        outputs = []
        for head_outputs in self.head_outputs.values():
            outputs.extend(head_outputs)
        return outputs
    
    @property
    def standard_heads(self) -> List[str]:
        """Get list of standard (non-skip) head names."""
        return [h for h, t in self.head_types.items() if t == 'standard']
    
    @property
    def skip_heads(self) -> List[str]:
        """Get list of skip head names."""
        return [h for h, t in self.head_types.items() if t == 'skip']


@dataclass
class PhysicsInformedConfig(FederatedConfig):
    """
    Configuration for Phase 6: Physics-Informed Federated DeepMMNet.
    
    Extends FederatedConfig with physics constraint settings.
    
    Additional Attributes
    ---------------------
    use_physics_loss : bool
        Whether to include physics constraint losses
    physics_loss_weight : float
        Overall weight for physics loss term
    tier1_weight : float
        Weight for Tier 1 (hard) constraints
    tier2_weight : float  
        Weight for Tier 2 (soft) constraints
    tier3_weight : float
        Weight for Tier 3 (monitor-only) constraints
    physics_warmup_epochs : int
        Number of epochs before enabling physics loss
    """
    
    # Physics loss configuration
    use_physics_loss: bool = True
    physics_loss_weight: float = 0.1
    physics_weight_max: float = 0.1
    
    # Tier weights (Tier 1: hard, Tier 2: soft, Tier 3: monitor)
    tier1_weight: float = 1.0
    tier2_weight: float = 0.5
    tier3_weight: float = 0.0  # Monitor only, don't backprop
    
    # Physics loss warmup
    physics_warmup_epochs: int = 10
    physics_ramp_epochs: int = 30

    # Curriculum training schedule
    phase1_epochs: int = 50
    phase2_epochs: int = 50
    phase3_epochs: int = 50
    phase2_head_lr_scale: float = 0.1
    phase3_head_lr_scale: float = 0.1
    
    # Physical constants
    water_density: float = 997.0  # kg/m³
    water_specific_heat: float = 4186.0  # J/(kg·K)
    gpm_to_m3_s: float = 6.30902e-5
    
    def __post_init__(self):
        super().__post_init__()
        assert self.physics_loss_weight >= 0, "physics_loss_weight must be non-negative"
        assert self.physics_warmup_epochs >= 0, "physics_warmup_epochs must be non-negative"


# Convenience aliases
Phase1Config = LSTMConfig
Phase2Config = DeepONetConfig
Phase3Config = HybridDeepONetConfig
Phase4Config = DomainDeepONetConfig
Phase5Config = FederatedConfig
Phase6Config = PhysicsInformedConfig


def create_domain_configs(base_config: Optional[SurrogateConfig] = None) -> Dict[str, DomainDeepONetConfig]:
    """
    Create configurations for all domains.
    
    Parameters
    ----------
    base_config : SurrogateConfig, optional
        Base configuration to inherit system settings from
        
    Returns
    -------
    Dict[str, DomainDeepONetConfig]
        Dictionary mapping domain names to their configs
    """
    configs = {}
    for domain in DOMAIN_OUTPUTS.keys():
        if base_config is not None:
            configs[domain] = DomainDeepONetConfig.for_domain(
                domain,
                system_name=base_config.system_name,
                num_cdus=base_config.num_cdus,
                cdu_ids=base_config.cdu_ids,
                history_steps=base_config.history_steps,
                prediction_steps=base_config.prediction_steps,
                subsample_factor=base_config.subsample_factor,
                train_ratio=base_config.train_ratio,
                val_ratio=base_config.val_ratio,
                batch_size=base_config.batch_size,
                input_patterns=base_config.input_patterns,
                output_patterns=base_config.output_patterns,
            )
        else:
            configs[domain] = DomainDeepONetConfig.for_domain(domain)
    return configs


__all__ = [
    'OutputType',
    'SystemName',
    'DomainType',
    'SurrogateConfig',
    'LSTMConfig',
    'DeepONetConfig',
    'HybridDeepONetConfig',
    'DomainDeepONetConfig',
    'FederatedConfig',
    'PhysicsInformedConfig',
    'Phase1Config',
    'Phase2Config',
    'Phase3Config',
    'Phase4Config',
    'Phase5Config',
    'Phase6Config',
    'create_domain_configs',
    'SYSTEM_DEFAULTS',
    'DEFAULT_INPUT_PATTERNS',
    'DEFAULT_OUTPUT_PATTERNS',
    'OUTPUT_CLASSIFICATION',
    'DOMAIN_OUTPUTS',
    'FEDERATED_HEAD_OUTPUTS',
    'HEAD_TYPES',
]