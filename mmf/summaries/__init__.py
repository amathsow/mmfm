# For now, we'll use MMD's summary classes
import sys
import os

# Add MMD to path to import summaries
mmd_path = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'mmd')
if mmd_path not in sys.path:
    sys.path.append(mmd_path)

try:
    from mmd.summaries.summary_trajectory_generation import SummaryTrajectoryGeneration
    SUMMARIES_AVAILABLE = True
except ImportError:
    print("Warning: Could not import summaries from MMD.")
    SUMMARIES_AVAILABLE = False
    
    # Create a dummy summary class if MMD summaries not available
    class SummaryTrajectoryGeneration:
        def __init__(self, **kwargs):
            pass
        
        def summary_fn(self, **kwargs):
            pass

__all__ = ['SummaryTrajectoryGeneration'] 