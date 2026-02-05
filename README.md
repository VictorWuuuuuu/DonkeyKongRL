#  Double DQN Agent for Atari Donkey
This is a group project collaborated with Victor Wu, Daniel Birouty, Nisarga Patil, Haroon Ahmed.

This project implements a **Double Deep Q-Network (DDQN)** agent trained to play **Atari Donkey Kong** using the Arcade Learning Environment (ALE). The focus is on building a stable, reproducible reinforcement learning pipeline rather than maximizing game score.

---

## Overview

The agent uses value-based reinforcement learning with standard Atari preprocessing and stability techniques. The codebase is modular and script-driven, supporting checkpointing, resumable training, and GIF-based evaluation.

Key components:
- Double DQN target updates to reduce Q-value overestimation
- Experience replay for sample efficiency
- Grayscale preprocessing and 4-frame stacking
- Epsilon-greedy exploration with linear decay

---

## Core Techniques

- **Double DQN**  
  Online network selects actions; target network evaluates them to stabilize learning.

- **Experience Replay**  
  Transitions are sampled uniformly to break temporal correlations.

- **Frame Processing**
  - RGB → grayscale
  - Resize to 84×84
  - Stack last 4 frames

- **Checkpointing**
  - Saves model, optimizer, and training state
  - Training can resume from the latest checkpoint

## Model
In this project, we adapt a convolutional neural network (CNN) architecture by incorporating residual connections inspired by ResNet. Given the project’s computational constraints—specifically, training on Google Colab using a T4 GPU—we aimed to achieve sufficient representational depth without substantially increasing the number of network layers.

The model consists of three fully connected layers following the convolutional components. To reduce computational cost, the input screen is downsampled to an 11 × 11 representation. While this approach improved training efficiency, our results indicate that the reduction in spatial resolution was likely too aggressive. The lower granularity limited the model’s ability to precisely navigate around obstacles, suggesting that higher-resolution inputs may be necessary for improved performance. The structure is explained below.

Input: (4, 84, 84) stacked grayscale frames
Output: Q-values for each action

Conv(32, 8×8, stride 4)
Conv(64, 4×4, stride 2)
Conv(64, 3×3, stride 1)
FC(512)
FC(num_actions)
Loss: Huber loss (SmoothL1Loss)

## Training
Staring train cycle:
``` bash
python scripts/train.py
```
To resume from last training checkpoint:
``` bash
python scripts/train.py --resume
```
The checkpoints are saved to:
``` bash
artifacts/checkpoints
```

## Evaluation and gif:
``` bash
python scripts/eval.py \
--checkpoint artifacts/checkpoints/latest.pth \
--out artifacts/gifs/donkeykong_eval.gif
```
![DDQN Agent Playing Donkey Kong](assets/1kepPlot_Run3.png)
![DDQN Agent Playing Donkey Kong](assets/latest_eval.gif)


## Motivation 
This project was built to deepen understanding of:
- stability issues in deep reinforcement learning
- translating RL research ideas into clean, reproducible code
- building end-to-end training and evaluation pipelines

## Future Work
- Prioritized experience replay
- Dueling DQN
- Training curve visualization
- Multi-seed evaluation