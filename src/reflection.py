
import torch
import numpy as np

class RecursiveReflector:
    def __init__(self, num_nodes=50, window=10, surprise_thresh=0.05):
        self.num_nodes = num_nodes
        self.window = window
        self.threshold = surprise_thresh
        
        # HISTORY: Rolling buffer of errors [Window, Nodes]
        self.error_history = []
        
        # PLASTICITY: Current Temperature per Node
        # Start at 0.5 (Moderate Plasticity)
        self.temperatures = torch.ones(num_nodes) * 0.5

    def observe(self, pred, target):
        """
        Input: 
            pred, target: (Batch, Time, Nodes, 1) or (Batch, Time, Nodes, Dim)
        Output: 
            Updated Temperature Vector (Nodes)
        """
        # Ensure tensor
        if not isinstance(pred, torch.Tensor):
            pred = torch.tensor(pred)
        if not isinstance(target, torch.Tensor):
            target = torch.tensor(target)
            
        # 1. Calculate MSE per node (average over batch & time & features)
        # Assumes shape (Batch, Time, Nodes, Dim)
        # We want error per NODE.
        # Square error
        sq_diff = (pred - target)**2
        # Mean over Batch(0), Time(1), Dim(3). Keep Nodes(2).
        # Check dim count
        if pred.dim() == 4:
            dims_to_reduce = [0, 1, 3]
            batch_error = torch.mean(sq_diff, dim=dims_to_reduce).detach().cpu()
        elif pred.dim() == 3: # (Batch, Nodes, Dim)
             dims_to_reduce = [0, 2]
             batch_error = torch.mean(sq_diff, dim=dims_to_reduce).detach().cpu()
        else:
            # Fallback
            batch_error = torch.mean(sq_diff).detach().cpu()
        
        # 2. Update Rolling History
        self.error_history.append(batch_error)
        if len(self.error_history) > self.window:
            self.error_history.pop(0)
            
        return self._reflect()

    def _reflect(self):
        """
        The Meta-Cognitive Logic:
        High Error -> Melt (High Temp) -> Explore new parents
        Low Error  -> Freeze (Low Temp) -> Crystallize structure
        """
        if len(self.error_history) < 2:
            return self.temperatures

        # Average recent error
        # Stack list of tensors -> (Window, Nodes)
        avg_err = torch.stack(self.error_history).mean(dim=0) # (Nodes)
        
        # Control Loop
        for i in range(self.num_nodes):
            if avg_err[i] > self.threshold:
                # SURPRISE: "I don't understand this node."
                # Heat up to break local minima (Max temp 5.0)
                self.temperatures[i] = min(5.0, self.temperatures[i] * 1.2)
            else:
                # MASTERY: "I can predict this perfectly."
                # Cool down to lock in the graph (Min temp 0.01)
                self.temperatures[i] = max(0.01, self.temperatures[i] * 0.9)
                
        return self.temperatures
