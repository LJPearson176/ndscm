import torch

class NuPlanAdapter:
    """
    Adapts multi-agent trajectory data (e.g. nuPlan) to N-DSCM Schema.
    """
    @staticmethod
    def map_to_schema(ego_state, agents_state, map_features=None):
        """
        Maps raw nuPlan data to LatentState Z.
        
        Args:
           ego_state: Tensor [Batch, Time, Features] (x, y, v, yaw...)
           agents_state: Tensor [Batch, Time, Num_Agents, Features]
           
        Returns:
            Z: [Batch, Time, 1 + Num_Agents, Dim]
        """
        # Placeholder Feature Extractor (e.g. MLP encoder)
        # We assume input features need embedding to Latent Dim
        
        # For this Adapter, we align the tensors.
        # N-DSCM expects [Batch, Time, Sequence(Nodes), Dim]
        
        # 1. Expand Ego to match Agents structure: [Batch, Time, 1, Features]
        ego_state = ego_state.unsqueeze(2)
        
        # 2. Concatenate: [Batch, Time, 1 + Num_Agents, Features]
        full_state = torch.cat([ego_state, agents_state], dim=2)
        
        # 3. Encode to Latent Dim (Mocking an encoder here)
        # In practice, this would use a loaded Encoder Network.
        # Returning raw features for now assuming they match or will be embedded later.
        return full_state

    @staticmethod
    def define_edges(z_t, distance_threshold: float = 2.0):
        """
        Defines priors for the Causal Graph G(t) based on spatial proximity.
        Can be used as an attention mask.
        
        z_t: [Batch, Nodes, Features] (Assuming x,y are first 2 features)
        Returns: Adjacency Matrix [Batch, Nodes, Nodes] (1 if close, 0 else)
        """
        batch_size, num_nodes, _ = z_t.size()
        
        # Extract x, y (Assuming indices 0, 1)
        xy = z_t[:, :, :2] 
        
        # Compute pairwise distance: ||xy_i - xy_j||
        # (B, N, 1, 2) - (B, 1, N, 2) -> (B, N, N, 2)
        diff = xy.unsqueeze(2) - xy.unsqueeze(1)
        dist = torch.norm(diff, dim=-1)
        
        # Threshold
        adj = (dist < distance_threshold).float()
        
        # Remove self-loops (optional, but finding neighbors implies others)
        # However, attention usually includes self. Let's keep self loop as 1.
        
        return adj

class MockNuPlanDataset(torch.utils.data.Dataset):
    """
    Simulates a NuPlan dataset: [Batch, Time, Nodes, Features]
    """
    def __init__(self, num_samples=100, seq_len=50, num_nodes=5, feat_dim=4):
        self.data = []
        for _ in range(num_samples):
            # Generate random trajectories (brownian motionish)
            # Start positions
            pos = torch.randn(num_nodes, 2) * 10 # Spread out in 10x10 area
            traj = []
            vel = torch.randn(num_nodes, 2) * 0.1
            
            for t in range(seq_len):
                pos = pos + vel + torch.randn(num_nodes, 2) * 0.05
                # Simple features: x, y, vx, vy
                state = torch.cat([pos, vel], dim=-1)
                traj.append(state)
            
            # Stack: [Time, Nodes, Feat]
            traj_tensor = torch.stack(traj)
            self.data.append(traj_tensor)
            
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        # Return [Time, Nodes, Feat]
        return self.data[idx]
