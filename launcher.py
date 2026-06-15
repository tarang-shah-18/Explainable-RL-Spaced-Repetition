import sys
import os

project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(project_root)
os.chdir(project_root)

import rl_core.env.gym_env
rl_core.env.gym_env.verify_gym_env()
