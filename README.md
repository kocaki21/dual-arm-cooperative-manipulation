# Dual-Arm Cooperative Manipulation using Jacobian-Based Inverse Kinematics

## Project Description
This project implements a dual-arm cooperative manipulation system using velocity-level Jacobian inverse kinematics in MuJoCo. Two 7-DOF robotic manipulators simultaneously grasp and transport an object while maintaining stable coordination.

## Key Features
- Jacobian-based velocity inverse kinematics
- Damped least-squares pseudo-inverse for singularity robustness
- Cooperative grasp synchronization
- Feedforward + feedback motion coordination
- Real-time kinematic simulation

## Tools & Technologies
- Python
- MuJoCo
- NumPy
- Robotics Kinematics

## How to Run
```bash
python main.py
