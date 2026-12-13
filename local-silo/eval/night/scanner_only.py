"""Run the scanner phase on its own (the ThinkPad's llama-server keeps running): 3 GLiNER models, fail-closed, baseline."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import night2
night2.OUT = night2.ROOT / 'runs' / 'night2'
night2.OUT.mkdir(parents=True, exist_ok=True)
night2.event('scanner_rerun_start')
night2.scanner_phase(time.time() + 3 * 3600, stop_llama=False)
night2.event('scanner_rerun_end')
