"""MuJoCo stand-in for a real-robot rig (Trossen WidowX AI + RGB-D head camera).

The three hardware/perception interfaces of inference/interfaces.py are implemented against a
simulated world, so the reference's policy wrapper (inference/policy.py), controller
(inference/controller.py) and control loop (inference/control_loop.py) run unchanged.

    world.SimWorld          the MuJoCo model, clock and renderer
    camera.SimCamera        Camera     -- RGB-D from the head camera
    arm.SimArm              RobotArm   -- Cartesian servo in the camera frame (IK + position servos)
    perception.SimPerception Perception -- object poses and the "clean" policy image
    run_sim                 closed-loop episodes and their scoring
    objects                 scene objects described in a config (box, tray, studded block)
    check_objects / check_reach / replay_demo
                            checks that need no policy: can the gripper do the task, can the
                            arm follow the recorded hand, does the recorded hand path do the task
"""
