## GOAL

Make a program (potentially cli but could also be gui) that can take in a video file and extract a tas file from it. This is non-trivial

## Process

The current process is as follows

read video file
start with empty tas
check for next possible inputs using evolutionary alg
compare with video using image tools
branch with 100 next best inputs
repeat process with each branch, keeping best 100 across all branches to prevent exponential growth
repeat this for each frame of video until tas is complete

## requirements

Flesh this plan out more
Make a good, usable programmatic interface to use mupen64 with python
