# Synthetic Target-State Embodiment v1

The qualification stand exposes one controlled grip site and a parallel-jaw
gripper. Positions are world-frame metres and orientations are quaternions
`[x,y,z,w]`. The resolved ToolSurface defines the exact controllable fields and
workspace limits.

The public observation carries both `left` and `right` end-effector state.
The CPU quickstart's `robot.submit_action` surface can target either arm.
The atomic qualification surface controls `right` as its single grip site;
on that surface `left` is a non-actionable qualification fixture.

## Actions

For the CPU quickstart, `robot.submit_action` accepts `arm` and `pose`, with
world-frame `position_m` and `orientation_xyzw`. A pose action preserves the
measured gripper value; a gripper action preserves the measured pose. Stay
inside the run's workspace bounds. An accepted action consumes the current
observation and produces a fresh observation on the next outer turn.

## Observations

`agentview` is a fixed scene camera and `wrist` moves with the grip site. Both
provide aligned RGB, metric depth and current calibration through the public
observation boundary. Pixels use top-left `(u,v)` coordinates. A marked scene
surface is not automatically the controlled grip site or an object grasp point.

The stand validates target-state submission and observation sequencing; it
does not establish contact, grasp retention, placement or task success. Verify
only claims supported by a fresh public observation.
