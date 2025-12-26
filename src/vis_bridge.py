import torch
import networkx as nx
from pyvis.network import Network
from typing import Dict, List, Optional
import matplotlib.colors as mcolors

class VisBridge:
    """
    Bridges NeuralDSCM internal state to PyVis Network for visualization.
    """
    @staticmethod
    def state_to_pyvis(
        z_state: torch.Tensor, 
        attn_weights: torch.Tensor, 
        node_names: Dict[int, str], 
        entropy_scores: Optional[torch.Tensor] = None
    ) -> Network:
        """
        Converts PyTorch tensors to PyVis Network.
        
        Args:
            z_state: [Nodes, Dim] - Current Latent State (Magnitude determines size)
            attn_weights: [Heads, Nodes, Nodes] or [Nodes, Nodes] - Edges
            node_names: Mapping index -> name
            entropy_scores: [Nodes] - Uncertainty (determines color)
            
        Returns:
            net: PyVis Network object
        """
        # Initialize Network
        net = Network(height="600px", width="100%", bgcolor="#111111", font_color="white", notebook=False)
        # Force directed layout options
        net.force_atlas_2based(gravity=-50, central_gravity=0.01, spring_length=100, spring_strength=0.08, damping=0.4, overlap=0)
        
        num_nodes = z_state.size(0)
        
        # 1. Add Nodes
        for i in range(num_nodes):
            name = node_names.get(i, f"Node_{i}")
            
            # Size = Magnitude of state L2 norm
            mag = torch.norm(z_state[i]).item()
            size = 10 + (mag * 5) # Base size 10
            
            # Color = Entropy (Green -> Red)
            # Normalize entropy 0..1 for color map?
            color = "#00ff00" # Default Green
            if entropy_scores is not None:
                score = entropy_scores[i].item()
                # Simple clamping, assuming score roughly 0..1 or small float
                norm_score = min(max(score * 20, 0), 1) # Scaling factor 10 arbitrary for viz
                # Interpolate Green to Red
                # r = norm_score * 255
                # g = (1 - norm_score) * 255
                # hex_c = f"#{int(r):02x}{int(g):02x}00"
                # Using matplotlib for better gradients
                cmap = mcolors.LinearSegmentedColormap.from_list("entropy", ["#00ff00", "#ff0000"])
                hex_c = mcolors.to_hex(cmap(norm_score))
                color = hex_c
                
            title = f"{name}\nMag: {mag:.2f}\nEntropy: {entropy_scores[i].item() if entropy_scores is not None else 0:.4f}"
            
            net.add_node(i, label=name, title=title, size=size, color=color, borderWidth=2, borderColor="#ffffff")
            
        # 2. Add Edges
        # Average attention heads
        if attn_weights.dim() == 3:
            avg_attn = attn_weights.mean(dim=0)
        else:
            avg_attn = attn_weights
            
        # Threshold edges to avoid clutter
        threshold = 0.05
        rows, cols = torch.where(avg_attn > threshold)
        
        for r, c in zip(rows.tolist(), cols.tolist()):
            if r == c: continue # Skip self loops for clarity? Or keep?
            weight = avg_attn[r, c].item()
            
            # Width = Weight
            width = weight * 5
            
            # Opacity
            # PyVis supports rgba strings? Or simple color.
            # Let's just vary width.
            
            net.add_edge(r, c, value=weight*10, title=f"Weight: {weight:.2f}", width=width, color="#555555", arrows="to")
            
        return net
