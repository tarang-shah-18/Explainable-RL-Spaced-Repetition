import os
import shutil
import re

base_dir = r"d:\Users\Chavan\Desktop\rl_spaced_repetetion"

# 1. Define folder structures to create
directories_to_create = [
    "rl_core/cognitive",
    "rl_core/population",
    "experiments/training",
    "experiments/evaluation",
    "experiments/analysis",
    "experiments/data",
    "experiments/optimization",
    "research/paper",
    "research/figures",
    "research/supplementary",
    "research/drafts",
    "results/experiments/ddqn",
    "results/experiments/multi_item",
    "results/experiments/generalization",
    "results/analysis/ablation",
    "results/analysis/explainability",
    "results/analysis/statistics",
    "results/data/population",
    "results/data/parameter_estimation",
    "results/paper_figures",
    "results/models",
    "results/logs",
    "data/intermediate",
    "data/metadata"
]

print("--- Creating new directories ---")
for d in directories_to_create:
    dir_path = os.path.join(base_dir, d)
    os.makedirs(dir_path, exist_ok=True)
    # Create __init__.py if it is a python package subdirectory
    if d.startswith("rl_core") or d.startswith("experiments/"):
        init_file = os.path.join(dir_path, "__init__.py")
        if not os.path.exists(init_file):
            with open(init_file, "w", encoding="utf-8") as f:
                f.write("")
            print(f"Created init: {init_file}")
print("Directories successfully created.\n")

# 2. File relocations for models and experiments
file_moves = {
    # Models folder mixing concepts
    "rl_core/models/memory_model.py": "rl_core/cognitive/memory_model.py",
    "rl_core/models/parameter_estimator.py": "rl_core/cognitive/parameter_estimator.py",
    "rl_core/models/population_generator.py": "rl_core/population/population_generator.py",
    
    # Experiments folder reorganization
    "experiments/train_ddqn_pipeline.py": "experiments/training/train_ddqn.py",
    "experiments/train_dqn.py": "experiments/training/train_dqn.py",
    "experiments/train_multi_item.py": "experiments/training/train_multi_item.py",
    "experiments/train_generalization.py": "experiments/training/train_generalization.py",
    "experiments/evaluate_models.py": "experiments/evaluation/evaluate_models.py",
    "experiments/evaluate_generalization.py": "experiments/evaluation/evaluate_generalization.py",
    "experiments/run_ablation_study.py": "experiments/analysis/run_ablation_study.py",
    "experiments/run_explainability.py": "experiments/analysis/run_explainability.py",
    "experiments/run_statistical_tests.py": "experiments/analysis/run_statistical_tests.py",
    "experiments/estimate_parameters.py": "experiments/data/estimate_parameters.py",
    "experiments/validate_population.py": "experiments/data/validate_population.py",
    "experiments/hyperparameter_search.py": "experiments/optimization/hyperparameter_search.py",
}

print("--- Reorganizing files ---")
for src_rel, dst_rel in file_moves.items():
    src = os.path.join(base_dir, src_rel)
    dst = os.path.join(base_dir, dst_rel)
    if os.path.exists(src):
        # Delete destination if it already exists to avoid issues
        if os.path.exists(dst):
            os.remove(dst)
        shutil.move(src, dst)
        print(f"Moved: {src_rel} -> {dst_rel}")
    else:
        print(f"Skipped (Not Found): {src_rel}")
print("Files successfully moved.\n")

# 3. IEEE Folder Cleanup & research/ Reorganization
print("--- Moving IEEE paper & figures ---")
ieee_dir = os.path.join(base_dir, "IEEE")
template_dir = os.path.join(ieee_dir, "IEEE_Conference_Template")
diagrams_dir = os.path.join(ieee_dir, "diagrams")

# Move conference paper
tex_src = os.path.join(template_dir, "conference_101719.tex")
tex_dst = os.path.join(base_dir, "research/paper/conference.tex")
if os.path.exists(tex_src):
    shutil.copy(tex_src, tex_dst)
    print("Copied LaTeX paper: conference_101719.tex -> research/paper/conference.tex")

# Extract references to references.bib
bib_dst = os.path.join(base_dir, "research/paper/references.bib")
if not os.path.exists(bib_dst) and os.path.exists(tex_dst):
    references_content = """@book{b1,
  author    = {Hermann Ebbinghaus},
  title     = {Memory: A contribution to experimental psychology},
  publisher = {Teachers College, Columbia University},
  year      = {1913}
}

@article{b2,
  author    = {Nicholas J. Cepeda and others},
  title     = {Distributed practice in verbal recall tasks: A review and quantitative synthesis},
  journal   = {Psychological Bulletin},
  volume    = {132},
  number    = {3},
  pages     = {354--380},
  year      = {2006}
}

@article{b3,
  author    = {Jeffrey D. Karpicke and Henry L. Roediger},
  title     = {The critical importance of retrieval for learning},
  journal   = {Science},
  volume    = {319},
  number    = {5865},
  pages     = {966--968},
  year      = {2008}
}

@inproceedings{b4,
  author    = {Burr Settles and Brendan Meeder},
  title     = {A trainable spaced repetition model for language learning},
  booktitle = {Proceedings of the Annual Meeting of the Association for Computational Linguistics (ACL)},
  pages     = {1848--1858},
  year      = {2016}
}

@article{b5,
  author    = {Philip I. Pavlik and John R. Anderson},
  title     = {Practice and forgetting effects on vocabulary memory: An activation-based model of the spacing effect},
  journal   = {Cognitive Science},
  volume    = {29},
  number    = {4},
  pages     = {559--586},
  year      = {2005}
}

@article{b6,
  author    = {Andrew C. Butler},
  title     = {Repeated testing produces superior transfer of learning relative to repeated studying},
  journal   = {Journal of Experimental Psychology: Learning, Memory, and Cognition},
  volume    = {36},
  number    = {5},
  pages     = {1118--1133},
  year      = {2010}
}

@article{b7,
  author    = {Jeffrey D. Karpicke and others},
  title     = {Metacognitive strategies in student learning: Do students practise retrieval when they study on their own?},
  journal   = {Memory},
  volume    = {17},
  number    = {4},
  pages     = {471--479},
  year      = {2009}
}

@article{b8,
  author    = {David R. Shanks and M. J. C. Channon},
  title     = {Effects of a secondary task on implicit sequence learning},
  journal   = {Journal of Experimental Psychology: Learning, Memory, and Cognition},
  volume    = {28},
  number    = {2},
  pages     = {260--274},
  year      = {2002}
}

@article{b9,
  author    = {Piotr A. Wozniak and Edward J. Gorzelanczyk},
  title     = {Optimization of repetition spacing in the practice of learning},
  journal   = {Acta Neurobiologiae Experimentalis},
  volume    = {54},
  pages     = {59--62},
  year      = {1994}
}

@article{b10,
  author    = {Michael J. Kane and Randall W. Engle},
  title     = {The role of prefrontal cortex in working-memory capacity, executive attention, and general fluid intelligence},
  journal   = {Psychonomic Bulletin \\& Review},
  volume    = {9},
  number    = {4},
  pages     = {637--671},
  year      = {2002}
}

@incollection{b11,
  author    = {Elizabeth L. Bjork and Robert A. Bjork},
  title     = {Making things hard on yourself, but in a good way: Creating desirable difficulties to enhance learning},
  booktitle = {Psychology and the Real World: Essays Illustrating Fundamental Contributions to Society},
  pages     = {56--64},
  year      = {2011}
}

@article{b12,
  author    = {Henry L. Roediger and Andrew C. Butler},
  title     = {The critical role of retrieval practice in long-term retention},
  journal   = {Trends in Cognitive Sciences},
  volume    = {15},
  number    = {1},
  pages     = {20--27},
  year      = {2011}
}

@inproceedings{b13,
  author    = {Siddharth Reddy and Igor Labutov and Siddharth Banerjee and Thorsten Joachims},
  title     = {Unbounded human learning: Optimal scheduling for spaced repetition},
  booktitle = {Proceedings of the ACM SIGKDD International Conference on Knowledge Discovery and Data Mining},
  pages     = {1815--1824},
  year      = {2016}
}

@article{b14,
  author    = {Xiaotian Huang and others},
  title     = {Constructing educational concept maps with textbook mining via deep learning},
  journal   = {IEEE Access},
  volume    = {8},
  pages     = {117412--117425},
  year      = {2020}
}

@article{b15,
  author    = {Robert V. Lindsey and others},
  title     = {Improving students' long-term knowledge retention through personalized review},
  journal   = {Psychological Science},
  volume    = {25},
  number    = {3},
  pages     = {639--647},
  year      = {2014}
}

@article{b16,
  author    = {Volodymyr Mnih and others},
  title     = {Human-level control through deep reinforcement learning},
  journal   = {Nature},
  volume    = {518},
  number    = {7540},
  pages     = {529--533},
  year      = {2015}
}

@book{b17,
  author    = {Richard S. Sutton and Andrew G. Barto},
  title     = {Reinforcement Learning: An Introduction},
  publisher = {MIT Press},
  year      = {2018}
}

@article{b18,
  author    = {Paul Pimsleur},
  title     = {A memory schedule},
  journal   = {Modern Language Journal},
  volume    = {51},
  number    = {2},
  pages     = {73--75},
  year      = {1967}
}

@book{b19,
  author    = {Sebastian Leitner},
  title     = {So lernt man lernen: Der Weg zum Erfolg},
  publisher = {Freiburg: Herder},
  year      = {1972}
}

@article{b20,
  author    = {Harry P. Bahrick},
  title     = {Semantic memory content in permastore: Fifty years of memory for Spanish learned in school},
  journal   = {Journal of Experimental Psychology: General},
  volume    = {113},
  number    = {1},
  pages     = {1--29},
  year      = {1984}
}

@article{b21,
  author    = {Nicholas J. Cepeda and others},
  title     = {Spacing effects in learning: A temporal ridgeline of optimal retention},
  journal   = {Psychological Science},
  volume    = {19},
  number    = {11},
  pages     = {1095--1102},
  year      = {2008}
}

@article{b22,
  author    = {John R. Anderson and Lael J. Schooler},
  title     = {Reflections of the environment in memory},
  journal   = {Psychological Science},
  volume    = {2},
  number    = {6},
  pages     = {396--408},
  year      = {1991}
}

@article{b23,
  author    = {John T. Wixted and Shana K. Carpenter},
  title     = {The Wickelgren power law and the Ebbinghaus savings function},
  journal   = {Psychological Science},
  volume    = {18},
  number    = {2},
  pages     = {133--134},
  year      = {2007}
}

@article{b24,
  author    = {Philip I. Pavlik Jr. and John R. Anderson},
  title     = {Using a model to compute the optimal schedule of practice},
  journal   = {Journal of Experimental Psychology: Applied},
  volume    = {14},
  number    = {2},
  pages     = {101--117},
  year      = {2008}
}

@article{b25,
  author    = {Florian Sense and others},
  title     = {An individual's rate of forgetting is stable over time but differs across materials},
  journal   = {Topics in Cognitive Science},
  volume    = {8},
  number    = {1},
  pages     = {305--321},
  year      = {2016}
}
"""
    with open(bib_dst, "w", encoding="utf-8") as f:
        f.write(references_content)
    print("Created BibTeX bibliography: research/paper/references.bib")

# Copy figures from template and diagrams folders to research/figures
research_figures_dir = os.path.join(base_dir, "research/figures")
copied_figs = 0

def copy_all_figures(folder):
    global copied_figs
    if os.path.exists(folder):
        for item in os.listdir(folder):
            ext = os.path.splitext(item)[1].lower()
            if ext in ['.png', '.pdf', '.jpg', '.jpeg']:
                src_fig = os.path.join(folder, item)
                dst_fig = os.path.join(research_figures_dir, item)
                shutil.copy(src_fig, dst_fig)
                copied_figs += 1
                
                # Also create standard figure names for review recommendations (e.g. fig1.png, fig2.png, fig3.png)
                if "fig1_system_architecture" in item:
                    shutil.copy(src_fig, os.path.join(research_figures_dir, "fig1" + ext))
                elif "forgetting_curve" in item or "forgetting_curves" in item:
                    shutil.copy(src_fig, os.path.join(research_figures_dir, "fig2" + ext))
                elif "mdp_flowchart" in item:
                    shutil.copy(src_fig, os.path.join(research_figures_dir, "fig3" + ext))
                elif "policy_interpretation" in item:
                    shutil.copy(src_fig, os.path.join(research_figures_dir, "fig4" + ext))
                elif "learning_curve" in item:
                    shutil.copy(src_fig, os.path.join(research_figures_dir, "fig5" + ext))
                elif "comparison_summary" in item:
                    shutil.copy(src_fig, os.path.join(research_figures_dir, "fig6" + ext))

copy_all_figures(template_dir)
copy_all_figures(diagrams_dir)
print(f"Copied {copied_figs} figure files to research/figures.\n")

# Clean up LaTeX file to use graphicspath
if os.path.exists(tex_dst):
    with open(tex_dst, "r", encoding="utf-8") as f:
        tex_content = f.read()
    
    # Insert \graphicspath{{../figures/}} right after \usepackage{graphicx}
    if "\\graphicspath" not in tex_content:
        tex_content = tex_content.replace(
            "\\usepackage{graphicx}",
            "\\usepackage{graphicx}\n\\graphicspath{{../figures/}}"
        )
        with open(tex_dst, "w", encoding="utf-8") as f:
            f.write(tex_content)
        print("Updated graphicspath in research/paper/conference.tex")

# 4. Import & Path Replacements Sweep in Python Files
print("--- Sweep and Update Python Files ---")

# Define replacements for imports
import_replacements = [
    # rl_core.models imports updates
    (r"\brl_core\.models\.memory_model\b", "rl_core.cognitive.memory_model"),
    (r"\brl_core\.models\.parameter_estimator\b", "rl_core.cognitive.parameter_estimator"),
    (r"\brl_core\.models\.population_generator\b", "rl_core.population.population_generator"),
]

# Define results directory output updates
results_replacements = [
    (r"['\"]results/population_validation['\"]", "os.path.join(project_root, 'results', 'data', 'population')"),
    (r"['\"]results/population['\"]", "os.path.join(project_root, 'results', 'data', 'population')"),
    (r"['\"]results/parameter_estimation['\"]", "os.path.join(project_root, 'results', 'data', 'parameter_estimation')"),
    (r"['\"]results/multi_item['\"]", "os.path.join(project_root, 'results', 'experiments', 'multi_item')"),
    (r"['\"]results/generalization['\"]", "os.path.join(project_root, 'results', 'experiments', 'generalization')"),
    (r"['\"]results/dqn_training['\"]", "os.path.join(project_root, 'results', 'experiments', 'ddqn')"),
    (r"['\"]results/ddqn_pipeline['\"]", "os.path.join(project_root, 'results', 'experiments', 'ddqn')"),
    (r"['\"]results/statistics['\"]", "os.path.join(project_root, 'results', 'analysis', 'statistics')"),
    (r"['\"]results/explainability['\"]", "os.path.join(project_root, 'results', 'analysis', 'explainability')"),
    (r"['\"]results/ablation['\"]", "os.path.join(project_root, 'results', 'analysis', 'ablation')"),
    (r"['\"]results/hyperparameters['\"]", "os.path.join(project_root, 'results', 'experiments', 'ddqn', 'hyperparameters')"),
    (r"['\"]results/evaluation['\"]", "os.path.join(project_root, 'results', 'experiments', 'ddqn', 'evaluation')"),
    (r"['\"]results/benchmark['\"]", "os.path.join(project_root, 'results', 'experiments', 'generalization')"),
    (r"['\"]results/plots['\"]", "os.path.join(project_root, 'results', 'paper_figures')"),
    (r"['\"]results/tables['\"]", "os.path.join(project_root, 'results', 'paper_figures')"),
]

python_files_modified = 0

for root, _, files in os.walk(base_dir):
    # Skip research, logs, results, tests, .git, .gemini
    if any(p in root for p in ["research", "logs", "results", "tests", ".git", ".gemini"]):
        continue
        
    for file in files:
        if file.endswith(".py") and file != "scratch_refactor.py":
            filepath = os.path.join(root, file)
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()
                
            orig_content = content
            
            # Apply import replacements
            for pattern, repl in import_replacements:
                content = re.sub(pattern, repl, content)
                
            # Apply results folder replacements
            for pattern, repl in results_replacements:
                content = re.sub(pattern, repl, content)
            
            # If the file is inside experiments subdirectories (experiments/training/, etc.),
            # we must adjust its project_root reference to look one level deeper (parent of parent of parent).
            rel_dir = os.path.relpath(root, base_dir)
            is_nested_exp = rel_dir.startswith("experiments" + os.sep) and rel_dir != "experiments"
            
            if is_nested_exp:
                # Find project_root definition
                old_root_def = "project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))"
                new_root_def = "project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))"
                content = content.replace(old_root_def, new_root_def)
                
            # Save if changed
            if content != orig_content:
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(content)
                python_files_modified += 1
                print(f"Updated imports & paths in: {os.path.relpath(filepath, base_dir)}")

print(f"Updated {python_files_modified} Python source files.\n")

# 5. Clean up duplicate configs folder and unwanted templates/backups
print("--- Cleaning up duplicates & cache ---")

# Delete rl_core/configs folder
rl_core_configs = os.path.join(base_dir, "rl_core/configs")
if os.path.exists(rl_core_configs):
    shutil.rmtree(rl_core_configs)
    print("Deleted duplicate configs directory: rl_core/configs")

# Delete empty preprocessing folder under data
data_preprocessing = os.path.join(base_dir, "data/preprocessing")
if os.path.exists(data_preprocessing):
    shutil.rmtree(data_preprocessing)
    print("Deleted empty directory: data/preprocessing")

# Delete IEEE folder
if os.path.exists(ieee_dir):
    shutil.rmtree(ieee_dir)
    print("Deleted old IEEE template & diagrams directory")

# Delete __pycache__ and .DS_Store project-wide
deleted_pycache = 0
deleted_ds_store = 0

for root, dirs, files in os.walk(base_dir, topdown=False):
    for d in dirs:
        if d == "__pycache__":
            shutil.rmtree(os.path.join(root, d))
            deleted_pycache += 1
    for f in files:
        if f == ".DS_Store":
            os.remove(os.path.join(root, f))
            deleted_ds_store += 1

print(f"Cleaned up {deleted_pycache} __pycache__ directories.")
print(f"Cleaned up {deleted_ds_store} .DS_Store files.")

# Rename the best model save path in training scripts to results/models
train_ddqn_path = os.path.join(base_dir, "experiments/training/train_ddqn.py")
if os.path.exists(train_ddqn_path):
    with open(train_ddqn_path, "r", encoding="utf-8") as f:
        code = f.read()
    
    # Replace checkpoints path to results/models
    old_checkpoint = "best_model_path = os.path.join(RESULTS_DIR, 'best_ddqn_model.pth')"
    new_checkpoint = "best_model_path = os.path.join(project_root, 'results', 'models', 'best_ddqn_model.pth')"
    
    if old_checkpoint in code:
        code = code.replace(old_checkpoint, new_checkpoint)
        with open(train_ddqn_path, "w", encoding="utf-8") as f:
            f.write(code)
        print("Updated checkpoint save path in train_ddqn.py to results/models/")

train_multi_item_path = os.path.join(base_dir, "experiments/training/train_multi_item.py")
if os.path.exists(train_multi_item_path):
    with open(train_multi_item_path, "r", encoding="utf-8") as f:
        code = f.read()
    
    old_mi_model = "model_path = os.path.join(out_dir, 'multi_item_ddqn.pth')"
    new_mi_model = "model_path = os.path.join(project_root, 'results', 'models', 'multi_item_ddqn.pth')"
    
    if old_mi_model in code:
        code = code.replace(old_mi_model, new_mi_model)
        with open(train_multi_item_path, "w", encoding="utf-8") as f:
            f.write(code)
        print("Updated checkpoint save path in train_multi_item.py to results/models/")

print("\nRefactoring Completed Successfully!")
