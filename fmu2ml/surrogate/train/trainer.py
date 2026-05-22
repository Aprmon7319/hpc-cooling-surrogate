"""
fmu2ml.surrogate.train.trainer - Unified trainer for surrogate models.

Provides a phase-aware trainer that handles all six surrogate model phases
with support for:
- Automatic phase detection and data format handling
- SLURM/NCCL-aware distributed training (DDP)
- Automatic Mixed Precision (AMP)
- Gradient clipping and learning rate scheduling
- Weights & Biases logging
- Checkpoint save/load with normalizer stats
"""

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader


try:
    from tqdm.auto import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    
try:
    import wandb

    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

from .callbacks import Callback, CallbackList, EarlyStopping, ModelCheckpoint
from .loss import (
    SurrogateLoss,
    PhysicsConstraintLoss,
    PhysicsConstraintConfig,
    create_loss,
)

__all__ = [
    "SurrogateTrainer",
    "TrainingHistory",
]


# =============================================================================
# Training History
# =============================================================================


@dataclass
class TrainingHistory:
    """Container for training history and metrics."""

    train_losses: Dict[str, List[float]] = field(default_factory=dict)
    val_losses: Dict[str, List[float]] = field(default_factory=dict)
    learning_rates: List[float] = field(default_factory=list)
    epochs_completed: int = 0
    best_val_loss: float = float("inf")
    best_epoch: int = 0
    training_time: float = 0.0
    phase_histories: Dict[str, "TrainingHistory"] = field(default_factory=dict)

    def add_epoch(
        self,
        train_losses: Dict[str, float],
        val_losses: Dict[str, float],
        lr: float,
    ) -> None:
        """Add an epoch's results to history."""
        for key, value in train_losses.items():
            if f"train_{key}" not in self.train_losses:
                self.train_losses[f"train_{key}"] = []
            self.train_losses[f"train_{key}"].append(value)

        for key, value in val_losses.items():
            if f"val_{key}" not in self.val_losses:
                self.val_losses[f"val_{key}"] = []
            self.val_losses[f"val_{key}"].append(value)

        self.learning_rates.append(lr)
        self.epochs_completed += 1

        # Track best
        total_val = val_losses.get("total", val_losses.get("combined_total", float("inf")))
        if total_val < self.best_val_loss:
            self.best_val_loss = total_val
            self.best_epoch = self.epochs_completed

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "learning_rates": self.learning_rates,
            "epochs_completed": self.epochs_completed,
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "training_time": self.training_time,
        }


# =============================================================================
# Surrogate Trainer
# =============================================================================


class SurrogateTrainer:
    """
    Phase-aware trainer for surrogate models.

    Supports all six phases with automatic detection and appropriate
    data handling, loss functions, and training protocols.

    Features:
    - Auto-detection of phase based on model type
    - Phase-specific training protocols (e.g., two-phase training for federated)
    - Distributed training support (DDP)
    - Automatic Mixed Precision (AMP)
    - Gradient clipping and cosine LR scheduling
    - W&B logging with offline fallback
    - Checkpoint management
    """

    # Phase detection mapping
    PHASE_MODEL_TYPES = {
        "BaselineLSTM": "lstm",
        "BasicDeepONet": "deeponet",
        "HybridDeepONet": "hybrid_deeponet",
        "DomainDeepONet": "domain_deeponet",
        "FederatedDeepMMNet": "federated",
        "PhysicsInformedFederatedDeepMMNet": "federated_pi",
    }

    # Head mappings for federated phases
    ALL_HEAD_NAMES = ["G_T", "G_V", "G_p", "G_Vs", "G_ps", "G_W"]
    HEAD_TARGET_MAP = {
        "G_T": "y_delta_T",
        "G_V": "y_delta_V",
        "G_p": "y_delta_p",
        "G_Vs": "y_delta_Vs",
        "G_ps": "y_delta_ps",
        "G_W": "y_delta_W",
    }
    HEAD_PRED_MAP = {
        "G_T": "pred_T",
        "G_V": "pred_V",
        "G_p": "pred_p",
        "G_Vs": "pred_Vs",
        "G_ps": "pred_ps",
        "G_W": "pred_W",
    }

    def __init__(
        self,
        model: nn.Module,
        config: Any,
        system: str = "summit",
        device: Optional[torch.device] = None,
        use_amp: bool = True,
        use_wandb: bool = False,
        wandb_project: str = "fmu2ml-surrogate",
        wandb_run_name: Optional[str] = None,
        checkpoint_dir: Optional[Union[str, Path]] = None,
        pred_to_physics: Optional[Any] = None,
        physics_loss_calc: Optional[PhysicsConstraintLoss] = None,
    ):
        """
        Initialize SurrogateTrainer.

        Args:
            model: Surrogate model to train
            config: Training configuration (phase-specific config dataclass)
            system: HPC system name ('summit', 'lassen', 'marconi100')
            device: Target device (auto-detected if None)
            use_amp: Whether to use Automatic Mixed Precision
            use_wandb: Whether to log to Weights & Biases
            wandb_project: W&B project name
            wandb_run_name: W&B run name
            checkpoint_dir: Directory for checkpoints
            pred_to_physics: PredictionToPhysics converter (Phase 6)
            physics_loss_calc: Physics loss calculator (Phase 6)
        """
        self.model = model
        self.config = config
        self.system = system
        self.use_amp = use_amp and torch.cuda.is_available()
        self.use_wandb = use_wandb and HAS_WANDB

        # Phase detection
        self.phase = self._detect_phase(model)

        # Device setup
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        self.model = self.model.to(self.device)

        # AMP setup
        self.scaler = GradScaler() if self.use_amp else None

        # Loss function
        physics_config = (
            PhysicsConstraintConfig() if self.phase == "federated_pi" else None
        )
        self.criterion = create_loss(self.phase, config, physics_config)

        # Physics components (Phase 6)
        self.pred_to_physics = pred_to_physics
        self.physics_loss_calc = physics_loss_calc

        # Optimizer and scheduler (initialized in fit())
        self.optimizer = None
        self.scheduler = None

        # Checkpoint directory
        if checkpoint_dir is not None:
            self.checkpoint_dir = Path(checkpoint_dir)
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.checkpoint_dir = None

        # W&B setup
        if self.use_wandb:
            wandb.init(
                project=wandb_project,
                name=wandb_run_name,
                config=vars(config) if hasattr(config, "__dict__") else config,
            )

        # Training state
        self.current_epoch = 0
        self.history = TrainingHistory()

        # Distributed training state
        self.is_distributed = False
        self.local_rank = 0
        self.world_size = 1

    def _detect_phase(self, model: nn.Module) -> str:
        """Detect model phase from class name."""
        class_name = model.__class__.__name__
        return self.PHASE_MODEL_TYPES.get(class_name, "lstm")

    def _cfg(self, *keys: str, default: Any = None) -> Any:
        """Read the first matching config attribute from multiple key styles."""
        for key in keys:
            if hasattr(self.config, key):
                return getattr(self.config, key)
        return default

    def _setup_distributed(self) -> None:
        """Setup distributed training if SLURM environment is detected."""
        if "SLURM_PROCID" in os.environ:
            self.local_rank = int(os.environ.get("SLURM_LOCALID", 0))
            self.world_size = int(os.environ.get("SLURM_NTASKS", 1))

            if self.world_size > 1:
                import torch.distributed as dist

                dist.init_process_group(backend="nccl")
                self.is_distributed = True

                self.model = nn.parallel.DistributedDataParallel(
                    self.model,
                    device_ids=[self.local_rank],
                )
                print(f"Distributed training: rank {self.local_rank}/{self.world_size}")

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        max_epochs: Optional[int] = None,
        callbacks: Optional[List[Callback]] = None,
    ) -> TrainingHistory:
        """
        Train the model.

        Automatically selects the appropriate training protocol based on phase:
        - Phase 1-4: Standard single-phase training
        - Phase 5: Two-phase training (round-robin + fine-tuning)
        - Phase 6: Three-phase curriculum (data-only + physics ramp + full physics)

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            max_epochs: Maximum epochs (overrides config)
            callbacks: List of callbacks

        Returns:
            TrainingHistory with all metrics
        """
        # Setup distributed if available
        self._setup_distributed()

        # Get max epochs from config or argument
        if max_epochs is None:
            max_epochs = getattr(self.config, "max_epochs", getattr(self.config, "MAX_EPOCHS", 100))

        # Route to appropriate training method
        if self.phase == "federated":
            return self._fit_federated(train_loader, val_loader, callbacks)
        elif self.phase == "federated_pi":
            return self._fit_physics_informed(train_loader, val_loader, callbacks)
        else:
            return self._fit_standard(train_loader, val_loader, max_epochs, callbacks)

    def _fit_standard(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        max_epochs: int,
        callbacks: Optional[List[Callback]] = None,
    ) -> TrainingHistory:
        """Standard training loop for Phase 1-4."""
        # Setup optimizer and scheduler
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=getattr(self.config, "learning_rate", getattr(self.config, "LEARNING_RATE", 1e-3)),
            weight_decay=getattr(self.config, "weight_decay", getattr(self.config, "WEIGHT_DECAY", 1e-5)),
        )
        self.scheduler = CosineAnnealingWarmRestarts(self.optimizer, T_0=20, T_mult=2)

        # Setup callbacks
        callback_list = CallbackList(callbacks or [])

        # Add default callbacks if none provided
        if not callbacks:
            callback_list.append(
                EarlyStopping(
                    patience=getattr(self.config, "patience", getattr(self.config, "PATIENCE", 20)),
                    verbose=self.local_rank == 0,
                )
            )
            if self.checkpoint_dir:
                callback_list.append(
                    ModelCheckpoint(
                        dirpath=self.checkpoint_dir,
                        save_best_only=True,
                        verbose=self.local_rank == 0,
                    )
                )

        callback_list.on_train_begin(self)

        # Training loop
        start_time = time.time()

        if self.local_rank == 0:
            print(f"\n{'='*70}")
            print(f"TRAINING — Phase: {self.phase.upper()}")
            print(f"{'='*70}")

        epoch_iter = range(max_epochs)
        if HAS_TQDM and self.local_rank == 0:
            epoch_iter = tqdm(epoch_iter, desc="Training")

        for epoch in epoch_iter:
            self.current_epoch = epoch
            callback_list.on_epoch_begin(epoch, self)

            # Train and validate
            train_losses = self._train_epoch(train_loader)
            val_losses = self._validate_epoch(val_loader)

            self.scheduler.step()

            # Record history
            lr = self.optimizer.param_groups[0]["lr"]
            self.history.add_epoch(train_losses, val_losses, lr)

            # Update progress bar
            if HAS_TQDM and self.local_rank == 0:
                epoch_iter.set_postfix(
                    {
                        "train": f"{train_losses.get('total', 0):.4f}",
                        "val": f"{val_losses.get('total', 0):.4f}",
                        "lr": f"{lr:.2e}",
                    }
                )

            # Log to W&B
            if self.use_wandb and self.local_rank == 0:
                wandb.log(
                    {
                        "epoch": epoch,
                        "train_loss": train_losses.get("total", 0),
                        "val_loss": val_losses.get("total", 0),
                        "learning_rate": lr,
                        **{f"train_{k}": v for k, v in train_losses.items()},
                        **{f"val_{k}": v for k, v in val_losses.items()},
                    }
                )

            # Callbacks
            if callback_list.on_epoch_end(epoch, train_losses, val_losses, self):
                if self.local_rank == 0:
                    print(f"\nEarly stopping at epoch {epoch + 1}")
                break

        self.history.training_time = time.time() - start_time
        callback_list.on_train_end(self)

        if self.local_rank == 0:
            t = self.history.training_time
            print(f"\nTraining complete.")
            print(f"  Epochs trained:       {self.history.epochs_completed}")
            print(f"  Best validation loss: {self.history.best_val_loss:.6f}")
            print(f"  Training time:        {t:.1f}s ({t/60:.1f} min)")

        return self.history

    def _fit_federated(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        callbacks: Optional[List[Callback]] = None,
    ) -> TrainingHistory:
        """
        Two-phase training for Federated DeepMMNet (Phase 5).

        Phase 1: Round-robin head training
        Phase 2: Joint fine-tuning with differential learning rates
        """
        start_time = time.time()

        if self.local_rank == 0:
            print(f"\n{'='*70}")
            print("TRAINING — Phase 5: Federated DeepMMNet")
            print(f"{'='*70}")

        # Phase 1: Round-Robin
        phase1_history = self._run_federated_phase1(train_loader, val_loader)
        self.history.phase_histories["phase1"] = phase1_history

        # Phase 2: Joint Fine-Tuning
        phase2_history = self._run_federated_phase2(train_loader, val_loader)
        self.history.phase_histories["phase2"] = phase2_history

        self.history.training_time = time.time() - start_time

        if self.local_rank == 0:
            print(f"\nTotal training time: {self.history.training_time:.1f}s")

        return self.history

    def _run_federated_phase1(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> TrainingHistory:
        """Phase 1: Round-robin training for all 6 heads."""
        if self.local_rank == 0:
            print(f"\n{'='*70}")
            print("PHASE 1: Round-Robin Training (6 Decoder Heads)")
            print(f"{'='*70}")

        phase1_epochs = self._cfg("phase1_epochs", "PHASE1_EPOCHS", default=50)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self._cfg("learning_rate", "LEARNING_RATE", default=1e-3),
            weight_decay=self._cfg("weight_decay", "WEIGHT_DECAY", default=1e-5),
        )
        self.scheduler = CosineAnnealingWarmRestarts(self.optimizer, T_0=15, T_mult=2)

        early_stopping = EarlyStopping(
            patience=self._cfg("patience", "PATIENCE", default=20),
            verbose=self.local_rank == 0,
        )

        history = TrainingHistory()

        epoch_iter = range(phase1_epochs)
        if HAS_TQDM and self.local_rank == 0:
            epoch_iter = tqdm(epoch_iter, desc="Phase 1")

        for epoch in epoch_iter:
            train_losses = self._train_epoch_federated(train_loader)
            val_losses = self._validate_epoch_federated(val_loader)
            self.scheduler.step()

            lr = self.optimizer.param_groups[0]["lr"]
            history.add_epoch(train_losses, val_losses, lr)

            if HAS_TQDM and self.local_rank == 0:
                epoch_iter.set_postfix(
                    {
                        "trn": f"{train_losses.get('total', 0):.4f}",
                        "val": f"{val_losses.get('total', 0):.4f}",
                        "T": f"{val_losses.get('G_T', 0):.4f}",
                    }
                )

            if early_stopping(val_losses.get("total", 0), self.model):
                if self.local_rank == 0:
                    print(f"\nPhase 1 early stopping at epoch {epoch + 1}")
                break

        early_stopping.load_best(self.model)

        if self.local_rank == 0:
            print(f"Phase 1 best validation loss: {early_stopping.best_value:.6f}")

        return history

    def _run_federated_phase2(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> TrainingHistory:
        """Phase 2: Joint fine-tuning with differential learning rates."""
        lr = self._cfg("learning_rate", "LEARNING_RATE", default=1e-3)
        head_lr_scale = self._cfg("phase2_head_lr_scale", "PHASE2_HEAD_LR_SCALE", default=0.1)

        if self.local_rank == 0:
            print(f"\n{'='*70}")
            print("PHASE 2: Joint Fine-Tuning (6 Heads)")
            print(f"  Encoder LR: {lr}")
            print(f"  Head LR:    {lr * head_lr_scale}")
            print(f"{'='*70}")

        phase2_epochs = self._cfg("phase2_epochs", "PHASE2_EPOCHS", default=100)

        # Differential learning rates
        self.optimizer = torch.optim.AdamW(
            [
                {"params": self.model.get_encoder_params(), "lr": lr},
                {"params": self.model.get_all_head_params(), "lr": lr * head_lr_scale},
            ],
            weight_decay=self._cfg("weight_decay", "WEIGHT_DECAY", default=1e-5),
        )
        self.scheduler = CosineAnnealingWarmRestarts(self.optimizer, T_0=20, T_mult=2)

        early_stopping = EarlyStopping(
            patience=self._cfg("patience", "PATIENCE", default=20),
            verbose=self.local_rank == 0,
        )

        history = TrainingHistory()

        epoch_iter = range(phase2_epochs)
        if HAS_TQDM and self.local_rank == 0:
            epoch_iter = tqdm(epoch_iter, desc="Phase 2")

        for epoch in epoch_iter:
            train_losses = self._train_epoch_federated(train_loader)
            val_losses = self._validate_epoch_federated(val_loader)
            self.scheduler.step()

            lr_enc = self.optimizer.param_groups[0]["lr"]
            history.add_epoch(train_losses, val_losses, lr_enc)

            if HAS_TQDM and self.local_rank == 0:
                epoch_iter.set_postfix(
                    {
                        "trn": f"{train_losses.get('total', 0):.4f}",
                        "val": f"{val_losses.get('total', 0):.4f}",
                        "T": f"{val_losses.get('G_T', 0):.4f}",
                    }
                )

            if early_stopping(val_losses.get("total", 0), self.model):
                if self.local_rank == 0:
                    print(f"\nPhase 2 early stopping at epoch {epoch + 1}")
                break

        early_stopping.load_best(self.model)

        if self.local_rank == 0:
            print(f"Phase 2 best validation loss: {early_stopping.best_value:.6f}")

        return history

    def _fit_physics_informed(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        callbacks: Optional[List[Callback]] = None,
    ) -> TrainingHistory:
        """
        Three-phase curriculum training for Physics-Informed model (Phase 6).

        Phase 1: Data-only training (λ_physics = 0)
        Phase 2: Physics ramp (λ_physics: 0 → max)
        Phase 3: Full physics fine-tuning
        """
        start_time = time.time()

        if self.local_rank == 0:
            print(f"\n{'='*70}")
            print("TRAINING — Phase 6: Physics-Informed Federated DeepMMNet")
            print(f"{'='*70}")

        # Phase 1: Data-Only
        phase1_history = self._run_physics_phase1(train_loader, val_loader)
        self.history.phase_histories["phase1"] = phase1_history

        # Phase 2: Physics Ramp
        phase2_history = self._run_physics_phase2(train_loader, val_loader)
        self.history.phase_histories["phase2"] = phase2_history

        # Phase 3: Full Physics
        phase3_history = self._run_physics_phase3(train_loader, val_loader)
        self.history.phase_histories["phase3"] = phase3_history

        self.history.training_time = time.time() - start_time

        if self.local_rank == 0:
            print(f"\nTotal training time: {self.history.training_time:.1f}s")

        return self.history

    def _run_physics_phase1(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> TrainingHistory:
        """Phase 1: Data-only training."""
        if self.local_rank == 0:
            print(f"\n{'='*70}")
            print("PHASE 1: Data-Only Round-Robin Training (λ_physics = 0.0)")
            print(f"{'='*70}")

        phase1_epochs = self._cfg("phase1_epochs", "PHASE1_EPOCHS", default=50)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self._cfg("learning_rate", "LEARNING_RATE", default=1e-3),
            weight_decay=self._cfg("weight_decay", "WEIGHT_DECAY", default=1e-5),
        )
        self.scheduler = CosineAnnealingWarmRestarts(self.optimizer, T_0=15, T_mult=2)

        early_stopping = EarlyStopping(
            patience=self._cfg("patience", "PATIENCE", default=20),
            verbose=self.local_rank == 0,
        )

        history = TrainingHistory()

        epoch_iter = range(phase1_epochs)
        if HAS_TQDM and self.local_rank == 0:
            epoch_iter = tqdm(epoch_iter, desc="Phase 1")

        for epoch in epoch_iter:
            train_losses = self._train_epoch_physics(train_loader, physics_weight=0.0)
            val_losses = self._validate_epoch_physics(val_loader, physics_weight=0.0)
            self.scheduler.step()

            lr = self.optimizer.param_groups[0]["lr"]
            history.add_epoch(train_losses, val_losses, lr)

            if HAS_TQDM and self.local_rank == 0:
                epoch_iter.set_postfix(
                    {
                        "trn": f"{train_losses.get('data_total', 0):.4f}",
                        "val": f"{val_losses.get('data_total', 0):.4f}",
                    }
                )

            if early_stopping(val_losses.get("data_total", 0), self.model):
                if self.local_rank == 0:
                    print(f"\nPhase 1 early stopping at epoch {epoch + 1}")
                break

        early_stopping.load_best(self.model)
        return history

    def _run_physics_phase2(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> TrainingHistory:
        """Phase 2: Introduce physics gradually."""
        physics_max = self._cfg("physics_weight_max", "PHYSICS_WEIGHT_MAX", default=0.1)
        ramp_epochs = self._cfg("physics_ramp_epochs", "PHYSICS_RAMP_EPOCHS", default=30)
        lr = self._cfg("learning_rate", "LEARNING_RATE", default=1e-3)
        head_lr_scale = self._cfg("phase2_head_lr_scale", "PHASE2_HEAD_LR_SCALE", default=0.1)

        if self.local_rank == 0:
            print(f"\n{'='*70}")
            print("PHASE 2: Introduce Physics Losses (Curriculum Ramp)")
            print(f"  λ_physics: 0.0 → {physics_max} over {ramp_epochs} epochs")
            print(f"{'='*70}")

        phase2_epochs = self._cfg("phase2_epochs", "PHASE2_EPOCHS", default=50)

        self.optimizer = torch.optim.AdamW(
            [
                {"params": self.model.get_encoder_params(), "lr": lr},
                {"params": self.model.get_all_head_params(), "lr": lr * head_lr_scale},
            ],
            weight_decay=self._cfg("weight_decay", "WEIGHT_DECAY", default=1e-5),
        )
        self.scheduler = CosineAnnealingWarmRestarts(self.optimizer, T_0=20, T_mult=2)

        early_stopping = EarlyStopping(
            patience=self._cfg("patience", "PATIENCE", default=20),
            verbose=self.local_rank == 0,
        )

        history = TrainingHistory()

        epoch_iter = range(phase2_epochs)
        if HAS_TQDM and self.local_rank == 0:
            epoch_iter = tqdm(epoch_iter, desc="Phase 2")

        for epoch in epoch_iter:
            # Compute ramped physics weight
            ramp = min(epoch / max(ramp_epochs, 1), 1.0)
            physics_weight = physics_max * ramp

            train_losses = self._train_epoch_physics(train_loader, physics_weight)
            val_losses = self._validate_epoch_physics(val_loader, physics_weight)
            self.scheduler.step()

            lr_enc = self.optimizer.param_groups[0]["lr"]
            history.add_epoch(train_losses, val_losses, lr_enc)

            if HAS_TQDM and self.local_rank == 0:
                epoch_iter.set_postfix(
                    {
                        "data": f"{val_losses.get('data_total', 0):.4f}",
                        "phys": f"{val_losses.get('physics_total', 0):.4f}",
                        "λ": f"{physics_weight:.4f}",
                    }
                )

            if early_stopping(val_losses.get("combined_total", 0), self.model):
                if self.local_rank == 0:
                    print(f"\nPhase 2 early stopping at epoch {epoch + 1}")
                break

        early_stopping.load_best(self.model)
        return history

    def _run_physics_phase3(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> TrainingHistory:
        """Phase 3: Joint fine-tuning with full physics."""
        physics_weight = self._cfg("physics_weight_max", "PHYSICS_WEIGHT_MAX", default=0.1)
        lr = self._cfg("learning_rate", "LEARNING_RATE", default=1e-3)
        head_lr_scale = self._cfg("phase3_head_lr_scale", "PHASE3_HEAD_LR_SCALE", default=0.1)

        if self.local_rank == 0:
            print(f"\n{'='*70}")
            print("PHASE 3: Joint Fine-Tuning with Full Physics Weight")
            print(f"  λ_physics: {physics_weight} (constant)")
            print(f"{'='*70}")

        phase3_epochs = self._cfg("phase3_epochs", "PHASE3_EPOCHS", default=50)

        self.optimizer = torch.optim.AdamW(
            [
                {"params": self.model.get_encoder_params(), "lr": lr},
                {"params": self.model.get_all_head_params(), "lr": lr * head_lr_scale},
            ],
            weight_decay=self._cfg("weight_decay", "WEIGHT_DECAY", default=1e-5),
        )
        self.scheduler = CosineAnnealingWarmRestarts(self.optimizer, T_0=20, T_mult=2)

        early_stopping = EarlyStopping(
            patience=self._cfg("patience", "PATIENCE", default=20),
            verbose=self.local_rank == 0,
        )

        history = TrainingHistory()

        epoch_iter = range(phase3_epochs)
        if HAS_TQDM and self.local_rank == 0:
            epoch_iter = tqdm(epoch_iter, desc="Phase 3")

        for epoch in epoch_iter:
            train_losses = self._train_epoch_physics(train_loader, physics_weight)
            val_losses = self._validate_epoch_physics(val_loader, physics_weight)
            self.scheduler.step()

            lr_enc = self.optimizer.param_groups[0]["lr"]
            history.add_epoch(train_losses, val_losses, lr_enc)

            if HAS_TQDM and self.local_rank == 0:
                epoch_iter.set_postfix(
                    {
                        "data": f"{val_losses.get('data_total', 0):.4f}",
                        "phys": f"{val_losses.get('physics_total', 0):.4f}",
                        "comb": f"{val_losses.get('combined_total', 0):.4f}",
                    }
                )

            if early_stopping(val_losses.get("combined_total", 0), self.model):
                if self.local_rank == 0:
                    print(f"\nPhase 3 early stopping at epoch {epoch + 1}")
                break

        early_stopping.load_best(self.model)
        return history

    # =========================================================================
    # Training Epoch Methods
    # =========================================================================

    def _train_epoch(self, loader: DataLoader) -> Dict[str, float]:
        """Single training epoch for Phase 1-4."""
        self.model.train()
        total_losses: Dict[str, float] = {}
        n_batches = 0
        gradient_clip = self._cfg("gradient_clip", "GRADIENT_CLIP", default=1.0)

        for batch in loader:
            self.optimizer.zero_grad()

            # Forward pass (phase-specific)
            with autocast(enabled=self.use_amp):
                loss, loss_dict = self._forward_batch(batch)

            if torch.isnan(loss):
                continue

            # Backward pass
            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), gradient_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), gradient_clip)
                self.optimizer.step()

            # Accumulate losses
            for key, value in loss_dict.items():
                total_losses[key] = total_losses.get(key, 0.0) + value
            n_batches += 1

        return {k: v / max(n_batches, 1) for k, v in total_losses.items()}

    @torch.no_grad()
    def _validate_epoch(self, loader: DataLoader) -> Dict[str, float]:
        """Validation epoch for Phase 1-4."""
        self.model.eval()
        total_losses: Dict[str, float] = {}
        n_batches = 0

        for batch in loader:
            with autocast(enabled=self.use_amp):
                loss, loss_dict = self._forward_batch(batch)

            for key, value in loss_dict.items():
                total_losses[key] = total_losses.get(key, 0.0) + value
            n_batches += 1

        return {k: v / max(n_batches, 1) for k, v in total_losses.items()}

    def _forward_batch(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Forward pass for a single batch (Phase 1-4)."""
        if self.phase == "lstm":
            x = batch["x"].to(self.device, non_blocking=True)
            y = batch["y"].to(self.device, non_blocking=True)
            pred = self.model(x)
            return self.criterion(pred, y)

        elif self.phase in ("deeponet", "hybrid_deeponet"):
            x_temporal = batch["x_temporal"].to(self.device, non_blocking=True)
            x_algebraic = batch["x_algebraic"].to(self.device, non_blocking=True)
            y_temporal = batch["y_temporal"].to(self.device, non_blocking=True)
            y_algebraic = batch["y_algebraic"].to(self.device, non_blocking=True)

            if self.phase == "hybrid_deeponet":
                # Additional inputs for hybrid model
                last_temporal = batch["last_temporal_normalized"].to(self.device, non_blocking=True)
                temporal_mean = batch["temporal_mean"].to(self.device, non_blocking=True)
                temporal_cdu_idx = batch["temporal_cdu_indices"][0].to(self.device, non_blocking=True)
                algebraic_cdu_idx = batch["algebraic_cdu_indices"][0].to(self.device, non_blocking=True)

                output = self.model(
                    x_temporal, x_algebraic,
                    last_temporal, temporal_mean,
                    temporal_cdu_idx, algebraic_cdu_idx,
                )

                if isinstance(output, tuple):
                    if len(output) == 3:
                        pred_temporal, pred_algebraic, alpha = output
                    elif len(output) == 2:
                        pred_temporal, pred_algebraic = output
                        alpha = None
                    else:
                        raise ValueError(
                            f"Unexpected hybrid output tuple length: {len(output)}"
                        )
                elif isinstance(output, dict):
                    pred_temporal = output["temporal"]
                    pred_algebraic = output["algebraic"]
                    alpha = output.get("alpha")
                else:
                    raise ValueError(
                        f"Unexpected hybrid output type: {type(output)}"
                    )

                return self.criterion(pred_temporal, y_temporal, pred_algebraic, y_algebraic, alpha)
            else:
                pred_temporal, pred_algebraic = self.model(x_temporal, x_algebraic)
                return self.criterion(pred_temporal, y_temporal, pred_algebraic, y_algebraic)

        elif self.phase == "domain_deeponet":
            x = batch["x"].to(self.device, non_blocking=True)
            y = batch["y"].to(self.device, non_blocking=True)
            result = self.model(x)
            predictions = result["predictions"]
            return self.criterion(predictions, y)

        else:
            raise ValueError(f"Unknown phase for _forward_batch: {self.phase}")

    def _train_epoch_federated(self, loader: DataLoader) -> Dict[str, float]:
        """Training epoch for Federated model (Phase 5)."""
        self.model.train()
        losses = {h: 0.0 for h in self.ALL_HEAD_NAMES}
        losses["total"] = 0.0
        n_batches = 0
        gradient_clip = self._cfg("gradient_clip", "GRADIENT_CLIP", default=1.0)

        for batch in loader:
            u_hist = batch["u_hist"].to(self.device, non_blocking=True)
            y_hist = batch["y_hist"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad()

            with autocast(enabled=self.use_amp):
                output = self.model(u_hist, y_hist)

                batch_loss = torch.tensor(0.0, device=self.device)
                for head_name in self.ALL_HEAD_NAMES:
                    target = batch[self.HEAD_TARGET_MAP[head_name]].to(self.device, non_blocking=True)
                    pred = output[self.HEAD_PRED_MAP[head_name]]
                    head_loss = self.criterion._loss(pred, target)
                    batch_loss = batch_loss + head_loss
                    losses[head_name] += head_loss.item()

            if torch.isnan(batch_loss):
                continue

            if self.use_amp:
                self.scaler.scale(batch_loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), gradient_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), gradient_clip)
                self.optimizer.step()

            losses["total"] += batch_loss.item()
            n_batches += 1

        return {k: v / max(n_batches, 1) for k, v in losses.items()}

    @torch.no_grad()
    def _validate_epoch_federated(self, loader: DataLoader) -> Dict[str, float]:
        """Validation epoch for Federated model (Phase 5)."""
        self.model.eval()
        losses = {h: 0.0 for h in self.ALL_HEAD_NAMES}
        losses["total"] = 0.0
        n_batches = 0

        for batch in loader:
            u_hist = batch["u_hist"].to(self.device, non_blocking=True)
            y_hist = batch["y_hist"].to(self.device, non_blocking=True)

            with autocast(enabled=self.use_amp):
                output = self.model(u_hist, y_hist)

            batch_loss = 0.0
            for head_name in self.ALL_HEAD_NAMES:
                target = batch[self.HEAD_TARGET_MAP[head_name]].to(self.device, non_blocking=True)
                pred = output[self.HEAD_PRED_MAP[head_name]]
                head_loss = self.criterion._loss(pred, target).item()
                losses[head_name] += head_loss
                batch_loss += head_loss

            losses["total"] += batch_loss
            n_batches += 1

        return {k: v / max(n_batches, 1) for k, v in losses.items()}

    def _train_epoch_physics(
        self,
        loader: DataLoader,
        physics_weight: float,
    ) -> Dict[str, float]:
        """Training epoch with physics constraints (Phase 6)."""
        self.model.train()
        losses = {h: 0.0 for h in self.ALL_HEAD_NAMES}
        losses.update({"data_total": 0.0, "physics_total": 0.0, "combined_total": 0.0})
        physics_accumulator: Dict[str, float] = {}
        n_batches = 0
        gradient_clip = self._cfg("gradient_clip", "GRADIENT_CLIP", default=1.0)

        for batch in loader:
            u_hist = batch["u_hist"].to(self.device, non_blocking=True)
            y_hist = batch["y_hist"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad()

            with autocast(enabled=self.use_amp):
                output = self.model(u_hist, y_hist)

                # Data loss
                data_loss = torch.tensor(0.0, device=self.device)
                for head_name in self.ALL_HEAD_NAMES:
                    target = batch[self.HEAD_TARGET_MAP[head_name]].to(self.device, non_blocking=True)
                    pred = output[self.HEAD_PRED_MAP[head_name]]
                    head_loss = self.criterion._loss(pred, target)
                    data_loss = data_loss + head_loss
                    losses[head_name] += head_loss.item()

                # Physics loss
                physics_loss = torch.tensor(0.0, device=self.device)
                if (
                    physics_weight > 0.0
                    and self.pred_to_physics is not None
                    and self.physics_loss_calc is not None
                    and "predictions" in output
                ):
                    last_dynamic = batch["last_dynamic"].to(self.device, non_blocking=True)
                    raw_inputs = batch["raw_inputs_last"].to(self.device, non_blocking=True)

                    phys = self.pred_to_physics.convert(
                        output["predictions"], last_dynamic, raw_inputs, self.device
                    )
                    training_losses, _ = self.physics_loss_calc.compute_training_losses(phys)
                    physics_loss = self.physics_loss_calc.compute_weighted_total(training_losses)

                    for name, val in training_losses.items():
                        physics_accumulator[name] = physics_accumulator.get(name, 0.0) + val.item()

                total_loss = data_loss + physics_weight * physics_loss

            if torch.isnan(total_loss):
                continue

            if self.use_amp:
                self.scaler.scale(total_loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), gradient_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), gradient_clip)
                self.optimizer.step()

            losses["data_total"] += data_loss.item()
            losses["physics_total"] += physics_loss.item()
            losses["combined_total"] += total_loss.item()
            n_batches += 1

        result = {k: v / max(n_batches, 1) for k, v in losses.items()}
        for name, value in physics_accumulator.items():
            result[f"physics_{name}"] = value / max(n_batches, 1)
        return result

    @torch.no_grad()
    def _validate_epoch_physics(
        self,
        loader: DataLoader,
        physics_weight: float,
    ) -> Dict[str, float]:
        """Validation epoch with physics constraints (Phase 6)."""
        self.model.eval()
        losses = {h: 0.0 for h in self.ALL_HEAD_NAMES}
        losses.update({"data_total": 0.0, "physics_total": 0.0, "combined_total": 0.0})
        physics_accumulator: Dict[str, float] = {}
        n_batches = 0

        for batch in loader:
            u_hist = batch["u_hist"].to(self.device, non_blocking=True)
            y_hist = batch["y_hist"].to(self.device, non_blocking=True)

            with autocast(enabled=self.use_amp):
                output = self.model(u_hist, y_hist)

            # Data loss
            data_loss = 0.0
            for head_name in self.ALL_HEAD_NAMES:
                target = batch[self.HEAD_TARGET_MAP[head_name]].to(self.device, non_blocking=True)
                pred = output[self.HEAD_PRED_MAP[head_name]]
                head_loss = self.criterion._loss(pred, target).item()
                losses[head_name] += head_loss
                data_loss += head_loss

            # Physics loss
            physics_loss = 0.0
            if (
                physics_weight > 0.0
                and self.pred_to_physics is not None
                and self.physics_loss_calc is not None
                and "predictions" in output
            ):
                last_dynamic = batch["last_dynamic"].to(self.device, non_blocking=True)
                raw_inputs = batch["raw_inputs_last"].to(self.device, non_blocking=True)

                phys = self.pred_to_physics.convert(
                    output["predictions"], last_dynamic, raw_inputs, self.device
                )
                training_losses, _ = self.physics_loss_calc.compute_training_losses(phys)
                physics_loss = self.physics_loss_calc.compute_weighted_total(training_losses).item()

                for name, val in training_losses.items():
                    physics_accumulator[name] = physics_accumulator.get(name, 0.0) + val.item()

            losses["data_total"] += data_loss
            losses["physics_total"] += physics_loss
            losses["combined_total"] += data_loss + physics_weight * physics_loss
            n_batches += 1

        result = {k: v / max(n_batches, 1) for k, v in losses.items()}
        for name, value in physics_accumulator.items():
            result[f"physics_{name}"] = value / max(n_batches, 1)
        return result

    # =========================================================================
    # Checkpoint Management
    # =========================================================================

    def save_checkpoint(
        self,
        filepath: Union[str, Path],
        include_optimizer: bool = True,
        normalizer: Optional[Any] = None,
    ) -> None:
        """
        Save a training checkpoint.

        Args:
            filepath: Path to save checkpoint
            include_optimizer: Whether to include optimizer/scheduler state
            normalizer: Optional normalizer to save with checkpoint
        """
        checkpoint = {
            "epoch": self.current_epoch,
            "model_state_dict": self.model.state_dict(),
            "phase": self.phase,
            "history": self.history.to_dict(),
        }

        if include_optimizer and self.optimizer is not None:
            checkpoint["optimizer_state_dict"] = self.optimizer.state_dict()

        if include_optimizer and self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()

        if normalizer is not None:
            checkpoint["normalizer"] = normalizer.get_stats()

        if self.config is not None:
            checkpoint["config"] = (
                vars(self.config) if hasattr(self.config, "__dict__") else self.config
            )

        torch.save(checkpoint, filepath)

        if self.local_rank == 0:
            print(f"Checkpoint saved: {filepath}")

    def load_checkpoint(
        self,
        filepath: Union[str, Path],
        load_optimizer: bool = True,
    ) -> Dict[str, Any]:
        """
        Load a training checkpoint.

        Args:
            filepath: Path to checkpoint
            load_optimizer: Whether to load optimizer/scheduler state

        Returns:
            Checkpoint dictionary with any extra data
        """
        checkpoint = torch.load(filepath, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.current_epoch = checkpoint.get("epoch", 0)

        if load_optimizer and "optimizer_state_dict" in checkpoint:
            if self.optimizer is not None:
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if load_optimizer and "scheduler_state_dict" in checkpoint:
            if self.scheduler is not None:
                self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        if self.local_rank == 0:
            print(f"Checkpoint loaded: {filepath}")

        return checkpoint