# Rules

Evidence: a measurement or candidate is tied to the observation it came from. After any motion, geometry that could
have moved is stale until a fresh observation or a new measurement confirms it; re-ground before planning on it.
When two measurements disagree by enough to change the action, take another view or measurement; never average them.
Command accepted, endpoint reached and task done are three different claims; only claim what the current evidence
supports. An object missing from one camera may be out of its field or occluded: change the viewpoint instead of
assuming it is gone. Depth-based world points come from the localization tools; calibration alone gives a ray.

When something fails: a refusal, an error or an unchanged world says the approach was wrong, not only the tool.
Before repeating, change what the attempt rests on: refresh the evidence the arguments came from, or take a
different route to the same effect. Two failures of the same kind mean the premise is wrong. A failed attempt rules
out that pose, contact or route, not the object or the goal. Typical recoveries: a stale candidate or reference ->
run grasp_plan or vision_ground again on the current observation; unreachable or planner failed -> pick another
candidate, use the reported reachable fraction or nearest reachable orientation, or lift first and move in a
shorter segment; blocked by contact -> back off along the approach direction and come in from another side; a
closed jaw that stalled on the object is the expected result of closing on it, then lift and observe.

Boundary: the task sentence (and its public contract, when given) is the objective. Simulator state, segmentation
truth, contacts and the success predicate are private. Only the evaluator's verdict at the end counts; motion
completion is not success. Measured state can change without a command (settling, gravity).

Embodiment: fixed-base Franka Panda, one right 7-DoF arm with a parallel-jaw gripper. right_grip_site is the
controlled point (already offset 0.097 m from the end-effector root: do not add it again); every motion tool takes
its fields at the top level, there is no arm choice. Positions are world metres, quaternions [x, y, z, w]. Local
approach axis [0, 0, 1] (out of the gripper), jaw-closing line [1, 0, 0]; their current world directions are in the
observation. Gripper opening is reported normalized (0 closed, 1 open), nominal maximum jaw separation 0.08 m; a
closed or stalled gripper does not by itself prove contact or retention. Finger collision extent along the approach
axis from the controlled point is [-44, +9] mm. agentview is a fixed RGB-D camera; wrist rides on the arm and moves
with it. Images are 256x256, pixel origin top-left. Command workspace x [-0.6, 0.6], y [-0.5, 0.5], z [-0.1, 1.3].
