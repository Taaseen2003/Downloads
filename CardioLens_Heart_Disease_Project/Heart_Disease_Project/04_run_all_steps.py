"""Run the complete project pipeline in order."""
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
for script in ['01_data_cleaning.py', '02_visualizations.py', '03_train_models.py']:
    print(f'\n===== Running {script} =====', flush=True)
    subprocess.run([sys.executable, str(ROOT / script)], check=True, cwd=ROOT)
print('\nAll preparation, visualization and model-training steps completed.')
print('Next: streamlit run app.py')
