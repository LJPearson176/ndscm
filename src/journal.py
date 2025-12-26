from dataclasses import dataclass
from typing import List
import time
from .bridge import CausalEvent
from .llm import LLMClient
from .tools.cloud import WasabiLakehouse

@dataclass
class ResearchEntry:
    timestamp: float
    trigger_event: CausalEvent
    predicted_outcome: str
    uncertainty: float
    hypothesis: str

import json
from dataclasses import asdict, is_dataclass
import os # Added for os.path.exists

class EpistemicJournal:
    """
    The 'Research Output' of the agent.
    Logs simulation results and flags anomalies/hypotheses.
    """
    def __init__(self, llm_client: LLMClient = None, filepath="epistemic_journal.json"):
        self.entries: List[ResearchEntry] = []
        self.llm = llm_client
        self.filepath = filepath
        # Initialize cloud client for auto-sync
        try:
            self.lake = WasabiLakehouse()
        except Exception:
            self.lake = None  # Cloud sync disabled if no credentials
        self.load_journal()
        
    def log_simulation(self, event: CausalEvent, mean_traj, std_traj, target_node_idx):
        """
        Analyzes the trajectory and writes an entry.
        """
        # Simple analysis: Change in Target Node state over time
        # mean_traj: [Time, 1, Nodes, Dim]
        # We need to extract scalar value (dim 0)
        
        try:
             # Ensure Tensor access is safe
             start_val = mean_traj[0, 0, target_node_idx, 0].item()
             end_val = mean_traj[-1, 0, target_node_idx, 0].item()
             change = end_val - start_val
             final_std = std_traj[-1, 0, target_node_idx, 0].item()
        except IndexError:
             # Fallback for unexpected shapes
             start_val = 0.0
             end_val = 0.0
             change = 0.0
             final_std = 0.0
        
        prediction_text = f"Node {target_node_idx} Value Delta: {change:.4f}"
        
        if self.llm:
            hypothesis = self.llm.generate_hypothesis(event.description, change, final_std)
        else:
            # Fallback
            hypothesis = "Consistent with known physics."
            if abs(change) > 0.5:
                 hypothesis = "STRONG Reaction. Potential regime shift."
            if final_std > 0.1:
                 hypothesis += " High Uncertainty - Unknown confounders possible."
             
        entry = ResearchEntry(
            timestamp=time.time(),
            trigger_event=event,
            predicted_outcome=prediction_text,
            uncertainty=final_std,
            hypothesis=hypothesis
        )
        
        # Deduplication: Check if we already logged a similar event recently
        # Normalize description to first 10 words to catch semantic duplicates
        desc_words = event.description.lower().split()[:10]
        event_hash = hash(' '.join(desc_words))
        
        recent_hashes = [
            hash(' '.join(e.get('trigger_event', {}).get('description', '').lower().split()[:10]))
            for e in self.entries[-50:]  # Check last 50 entries
        ]
        
        if event_hash in recent_hashes:
            print(f"[Journal] Skipping duplicate entry for: {event.description[:50]}...")
            return
        
        self.entries.append(asdict(entry))
        print(f"[Journal] New Entry: {prediction_text}\n[Journal] Hypothesis: {hypothesis}")
        self.save_journal() # Auto-save

    def save_journal(self):
        try:
            data = [e if isinstance(e, dict) else asdict(e) for e in self.entries]
            with open(self.filepath, "w") as f:
                json.dump(data, f, indent=2, default=str)
            # Auto-upload to S3 after local save
            if self.lake:
                self.lake.upload_journal(self.filepath)
        except Exception as e:
            print(f"Journal Save Failed: {e}")

    def load_journal(self):
        if not os.path.exists(self.filepath): return
        try:
            with open(self.filepath, "r") as f:
                data = json.load(f)
                # Reconstruct CausalEvent objects? Or keep as dict?
                # Simplification: Loading as dicts is fine for display
                # Ideally we map back to ResearchEntry but 'trigger_event' is complex.
                # Dashboard will just render the raw JSON-like structures.
                self.entries = data # Storing as dicts if loaded
        except Exception as e:
            print(f"Journal Load Failed: {e}")

    def clear(self):
         self.entries = []
         self.save_journal()

    def generate_report(self):
        """
        Synthesizes all entries into a coherent scientific narrative.
        """
        if not self.entries: return "## Scientific Report\n*No data available.*"
        
        # 1. Summarize Stats
        total_interventions = len(self.entries)
        avg_uncertainty = sum([e.get('uncertainty', 0) for e in self.entries]) / total_interventions if total_interventions else 0
        
        report = f"""
# 🧪 N-DSCM Experimental Report
**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}
**Total Interventions:** {total_interventions}
**Average Uncertainty:** {avg_uncertainty:.4f}

## Abstract
The Causal Agent conducted {total_interventions} experiments to probe the latent structural dynamics of the Macro-Economic system.

## Experimental Log
"""
        for i, e in enumerate(self.entries):
            report += f"\n### Experiment {i+1}: {e.get('trigger_event')}\n"
            report += f"- **Outcome:** {e.get('predicted_outcome')}\n"
            report += f"- **Hypothesis:** {e.get('hypothesis')}\n"
            
        report += "\n## Conclusion\n"
        
        if self.llm:
             # Ask LLM to synthesize
             context = "\n".join([f"Exp {i}: {e['hypothesis']}" for i, e in enumerate(self.entries)])
             synthesis = self.llm.generate_hypothesis("Synthesize these findings into a conclusion:", 0, 0)
             report += synthesis
        else:
             report += "Further analysis required to determine long-term causality."
             
        return report
