from src.journal import EpistemicJournal, ResearchEntry, CausalEvent
from dataclasses import asdict
import time

class ResidualHunter:
    def __init__(self, data_path="data/macro/macro_history_50.csv", journal: EpistemicJournal = None):
        try:
            self.df = pd.read_csv(data_path, index_col=0, parse_dates=True)
            # Normalize data for fair correlation comparison
            self.df = (self.df - self.df.mean()) / self.df.std()
            print(f"🕵️ Residual Hunter initialized with {data_path}")
        except FileNotFoundError:
            print(f"⚠️ Residual Hunter: Data file {data_path} not found.")
            self.df = None
            
        self.journal = journal
        
    def hunt_cause(self, target_node, residual_tensor, node_names):
        """
        Input:
            target_node: str (e.g., "Fin_Stress")
            residual_tensor: torch.Tensor (Batch, Time) or (Batch, Time, Dim)
            node_names: list of str
        Output:
            str: Name of the missing parent (or None)
        """
        if self.df is None: return None

        # 1. Flatten residuals to match dataframe time index length
        # Assuming residual_tensor covers the LAST batch of training
        # This is a bit tricky: Training happens on random batches, not necessarily aligned with end of DF.
        # Ideally, we should pass the timestamps of the batch. 
        # But for this "Gradient-Free" demo, we assume the batch represents a valid contiguous sequence
        # or we just correlate the SHAPE of the error with the SHAPE of dataframe variables *if* aligned.
        
        # NOTE: The User Request implies a simple correlation "Scan the entire dataset". 
        # But `residual_tensor` is only from the current batch.
        # IF the batch is small, correlation might be noisy. 
        # IF the batch is random from history, we can't map it to "Last Window".
        
        # CRITICAL ADAPTATION:
        # In `run_reflective_train.py`, we likely use `RandomSampler` or `BatchSampler`.
        # We need the INDICES of the batch to fetch the corresponding Ground Truth rows from self.df.
        # But `residual_tensor` is just values.
        # Simplification for Demo: 
        # If we can't align time, we can't correlate. 
        # HOWEVER, the prompt says: "Extract the residual vector... and hands it to PandasAI".
        # The code snippet: "Extract the last 'window_size' rows from the dataframe".
        # This assumes the batch IS the last window or we are hunting on the validation set (typically latest).
        # We will follow the provided logic: Assume `recent_history` matches `residual_tensor` length.
        # This works if we are running in a "Live" environment or sequential training.
        # If random batch, this is mathematically flawed but we will implement as requested for the prototype.
        
        window_size = residual_tensor.shape[1] if residual_tensor.dim() > 1 else residual_tensor.shape[0]
        
        # Extract the last 'window_size' rows from the dataframe (Heuristic alignment)
        recent_history = self.df.iloc[-window_size:].copy()
        
        # Flatten residuals
        # Residuals: (Batch, Time) -> Take mean over batch -> (Time)
        if residual_tensor.dim() > 1:
            residuals = residual_tensor.mean(dim=0).flatten().detach().cpu().numpy()
        else:
            residuals = residual_tensor.flatten().detach().cpu().numpy()
            
        # Truncate to match if needed (e.g. if batch > history)
        if len(residuals) > len(recent_history):
             residuals = residuals[-len(recent_history):]
        elif len(residuals) < len(recent_history):
             recent_history = recent_history.iloc[-len(residuals):]
        
        recent_history[f"{target_node}_residual"] = residuals
        
        # 2. Calculate Correlation Matrix
        # We want to know what correlates with the ERROR
        try:
            corr = recent_history.corr()[f"{target_node}_residual"]
        except Exception as e:
            # Can happen if constant values
            return None
            
        # 3. Filter Self and Target
        # Don't say "Fin_Stress correlates with Fin_Stress_residual"
        corr = corr.drop([f"{target_node}_residual", target_node], errors='ignore')
        
        # 4. Find the "Smoking Gun"
        # Look for correlation > 0.6 (Strong Signal)
        if corr.empty: return None
        
        best_candidate = corr.abs().idxmax()
        score = corr.abs().max()
        
        if score > 0.6:
            print(f"🕵️ Residual Hunter: Found that '{target_node}' error tracks with '{best_candidate}' (Corr: {score:.2f})")
            
            # Log to Journal
            if self.journal:
                event = CausalEvent(
                    source_node=best_candidate, 
                    target_node=target_node, 
                    interaction_type="Hidden_Correlation",
                    magnitude=score,
                    description=f"Residual Hunter Discovery: {target_node} error correlates with {best_candidate}"
                )
                
                entry = ResearchEntry(
                    timestamp=time.time(),
                    trigger_event=event,
                    predicted_outcome=f"Correlation {score:.2f}",
                    uncertainty=0.0,
                    hypothesis=f"Potential missing causal link from {best_candidate} to {target_node}."
                )
                self.journal.entries.append(asdict(entry))
                self.journal.save_journal()
                
            return best_candidate
        
        return None
