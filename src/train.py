import torch
import torch.nn as nn
import torch.optim as optim
from .dynamics import NeuralDSCM
from .schema import LatentState

class CounterfactualAugmentation:
    """
    Adversarial Counterfactual Injection.
    Perturbs a parent node's trajectory and forces the model to predict response.
    """
    @staticmethod
    def perturb(z_batch: torch.Tensor, intensity: float = 0.5):
        """
        Randomly selects a node and adds noise to mimic 'Do(X)' shift.
        """
        batch, seq, dim = z_batch.shape
        # Select random target node per batch item
        target_nodes = torch.randint(0, seq, (batch,))
        
        z_aug = z_batch.clone()
        for b in range(batch):
            node_idx = target_nodes[b]
            z_aug[b, node_idx, :] += torch.randn(dim) * intensity
            
        return z_aug, target_nodes

class LossWeightScheduler:
    """
    Dynamically adjusts loss weights during training.
    Used for Sparsity Annealing: High sparsity penalty early on to enforce DAG discovery.
    """
    def __init__(self, start_val: float, end_val: float, decay_steps: int):
        self.start_start = start_val
        self.end_val = end_val
        self.decay_steps = decay_steps
        self.current_step = 0
        
    def step(self):
        """
        Returns the current value and increments step.
        """
        if self.current_step >= self.decay_steps:
            return self.end_val
        
        # Linear decay
        val = self.start_start - (self.start_start - self.end_val) * (self.current_step / self.decay_steps)
        self.current_step += 1
        return val

from torch.utils.data import DataLoader
from streaming import StreamingDataLoader
from .data.streaming import NuPlanWasabiStream

class CausalTrainer:
    def __init__(self, model: NeuralDSCM, dataset=None, learning_rate: float = 1e-3, sparsity_scheduler: object = None, use_streaming: bool = False):
        self.model = model
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        # Scheduler or constant
        self.sparsity_scheduler = sparsity_scheduler
        self.loss_fn = nn.MSELoss()
        
        self.is_streaming = use_streaming
        if use_streaming and dataset:
            print("🚀 Initializing Infinite Buffer (Wasabi Stream)...")
            self.loader = StreamingDataLoader(dataset, batch_size=32, num_workers=0, pin_memory=True)
        elif dataset:
            self.loader = DataLoader(dataset, batch_size=32, shuffle=True)
        else:
            self.loader = None # User might set manually

    def train_step(self, t_query: torch.Tensor, z_batch: torch.Tensor, augment: bool = False):
        """
        Performs a single training step.
        Batch: [Batch, Time, Seq, Dim]
        """
        self.model.train()
        self.optimizer.zero_grad()
        
        # We use a simple strategy: Given Z(t_0), predict Z(t_1...t_N)
        # z_batch shape: [Batch, Time, Seq, Dim]
        z0 = z_batch[:, 0, :, :] # Initial state
        z_target = z_batch # Full trajectory
        
        # Determine integration times relative to t0=0
        t_span = t_query # [Time]
        
        if augment:
            # Shift Logic: modify z0 to z0', we expect the ODE to track the physics
            # Note: For real training, we need ground truth for perturbation.
            # In self-supervised "wild" data, we can't easily know ground truth counterfactual.
            # We apply noise as regularization here: Robustness check.
            z0, _ = CounterfactualAugmentation.perturb(z0)
        
        # Forward pass (Integration)
        # model.solve returns [Time, Batch, Seq, Dim]
        # We need to broadcast or ensure simple euler integration handles batch
        # We assume dataset has sequences suitable for euler stability or use smaller dt
        # Switch to rk4 for fixed step but higher order, better for demo stability
        z_pred = self.model.solve(z0, t_span, method='rk4')
        
        # Permute to [Batch, Time, Seq, Dim] to match target
        z_pred = z_pred.permute(1, 0, 2, 3)
        
        # Prediction Loss
        loss_pred = self.loss_fn(z_pred, z_target)
        
        # Structural Sparsity Regularization (L1 on Attention Weights)
        # We extract 'G_t' from a forward pass on the mean state to approximate
        _, attn_weights = self.model.causal_transformer(z0)
        
        # attn_weights shape: [Batch, Heads, Nodes, Nodes]
        # We average over Batch and Heads for sparsity
        
        # Get dynamic sparsity weight
        gamma = 1e-2 # Default
        if self.sparsity_scheduler:
            gamma = self.sparsity_scheduler.step()
            
        loss_sparsity = gamma * torch.mean(torch.abs(attn_weights))
        
        total_loss = loss_pred + loss_sparsity
        
        total_loss.backward()
        self.optimizer.step()
        
        return total_loss.item()
