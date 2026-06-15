import os
import shutil
import re

base_dir = r"d:\Users\Chavan\Desktop\rl_spaced_repetetion"
ieee_dir = os.path.join(base_dir, "IEEE")

directories = [
    "rl_core",
    "rl_core/agents",
    "rl_core/models",
    "rl_core/env",
    "rl_core/data",
    "rl_core/evaluation",
    "rl_core/baselines",
    "rl_core/training",
    "rl_core/utils",
    "rl_core/configs",
    "experiments",
    "results",
    "logs",
    "research"
]

for d in directories:
    os.makedirs(os.path.join(base_dir, d), exist_ok=True)
    if d.startswith("rl_core"):
        init_path = os.path.join(base_dir, d, "__init__.py")
        if not os.path.exists(init_path):
            with open(init_path, "w") as f:
                pass

file_mapping = {
    "rl_scheduler.py": "rl_core/agents/tabular_q.py",
    "memory_model.py": "rl_core/models/memory_model.py",
    "environment.py": "rl_core/env/spaced_repetition_env.py",
    "baseline_fixed.py": "rl_core/baselines/fixed.py",
    "baseline_sm2.py": "rl_core/baselines/sm2.py",
    "performance_metrics.py": "rl_core/evaluation/metrics.py",
    "pareto_analysis.py": "rl_core/evaluation/pareto_analysis.py",
    "pareto_enhanced.py": "rl_core/evaluation/pareto_enhanced.py",
    "pareto_final.py": "rl_core/evaluation/pareto_final.py",
    "efficiency_rl.py": "rl_core/evaluation/efficiency_rl.py",
    "generate_comparison.py": "rl_core/evaluation/generate_comparison.py",
    "generate_diagrams.py": "rl_core/evaluation/generate_diagrams.py",
    "run_experiments.py": "experiments/run_pipeline.py",
}

# Move files
for old, new in file_mapping.items():
    old_path = os.path.join(ieee_dir, old)
    new_path = os.path.join(base_dir, new)
    if os.path.exists(old_path):
        shutil.move(old_path, new_path)
        print(f"Moved {old} -> {new}")
    else:
        print(f"Skipped {old}")

# Move results folder contents
old_results = os.path.join(ieee_dir, "results")
new_results = os.path.join(base_dir, "results")
if os.path.exists(old_results):
    for item in os.listdir(old_results):
        s = os.path.join(old_results, item)
        d = os.path.join(new_results, item)
        if not os.path.exists(d):
            shutil.move(s, d)
            print(f"Moved result item {item}")

# Update imports in all moved python files
replacements = [
    (r"\bfrom memory_model import\b", "from rl_core.cognitive.memory_model import"),
    (r"\bimport memory_model\b", "from rl_core.models from rl_core.models import memory_model"),
    (r"\bfrom environment import\b", "from rl_core.env.spaced_repetition_env import"),
    (r"\bimport environment\b", "from rl_core.env import spaced_repetition_env as environment"),
    (r"\bfrom rl_scheduler import\b", "from rl_core.agents.tabular_q import"),
    (r"\bimport rl_scheduler\b", "from rl_core.agents import tabular_q as rl_scheduler"),
    (r"\bfrom baseline_fixed import\b", "from rl_core.baselines.fixed import"),
    (r"\bimport baseline_fixed\b", "from rl_core.baselines import fixed as baseline_fixed"),
    (r"\bfrom baseline_sm2 import\b", "from rl_core.baselines.sm2 import"),
    (r"\bimport baseline_sm2\b", "from rl_core.baselines import sm2 as baseline_sm2"),
    (r"\bfrom performance_metrics import\b", "from rl_core.evaluation.metrics import"),
    (r"\bimport performance_metrics\b", "from rl_core.evaluation import metrics as performance_metrics"),
]

def update_imports(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
    
    new_content = content
    for old_pattern, new_repl in replacements:
        new_content = re.sub(old_pattern, new_repl, new_content)
    
    if new_content != content:
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(new_content)
        print(f"Updated imports in {file_path}")

for root, _, files in os.walk(base_dir):
    if "IEEE" in root: continue
    for file in files:
        if file.endswith(".py"):
            update_imports(os.path.join(root, file))

print("Refactoring complete.")
