# CA-EHOP: UAV Relay Deployment for Emergency Mapping

This repository provides the source code for communication-aware UAV relay deployment and event-triggered optimization in emergency mapping missions.

## Overview

This project focuses on relay UAV redeployment for maintaining communication quality during real-time emergency mapping.  
The framework combines:

- event-triggered relay optimization
- particle swarm optimization (PSO)
- proximal policy optimization (PPO)
- communication-aware deployment for UAV emergency mapping scenarios

## Repository Structure

- `main4_modified.py` - main entry script
- `environment.py` - environment and scenario modeling
- `optimizer.py` - optimization module
- `agent.py` - PPO-related agent implementation
- `trigger.py` - event-trigger mechanism
- `deploy.py` - relay deployment logic
- `utils.py` - utility functions

## Requirements

This project is developed in Python.

Typical dependencies may include:

- numpy
- scipy
- matplotlib

Please install the required packages in your Python environment before running the code.

## Usage

Run the main script:

```bash
python main4_modified.py
