Candidate only: NOT cleared for direct real-robot replay.

Source run: inference_env_videos/Student_Object8_Limit1_V15_A50_20261021_163022
Source: batch_01_gpu1/joint_commands/object_8_env_00/episode_003_commands.csv
Simulation result: success, 182 policy steps, 18.2 seconds.
1456 command samples at 80 Hz, timestamps 0 .. 18.1875 seconds.

selected_object8_episode003_limited_sim.csv: original limited joint TARGETS, simulation sign convention.
selected_object8_episode003_limited_real_negated.csv: only six joint target angles inverted;
timestamps preserved, following the user's confirmed opposite real-robot joint directions.
No real driver/motor-name remapping has been performed.

Measured from CSV finite differences:
Command peak speed: 15.0016 deg/s; peak acceleration: 50.176 deg/s^2.
Small excess over configured target limits comes from float32/CSV quantization.
Actual peak speed: 15.25656 deg/s; actual peak acceleration: 365.44 deg/s^2.
Thus actual simulated motion did NOT satisfy both requested bounds.

End command velocity is nonzero. No deceleration-to-rest, hold or return-to-zero
segment was appended. Initial row is a small nonzero command, not a zero-state sample.
Real speed/acceleration limits, motion planning, feedback protection and collision
checks remain required. Success in simulation does not certify real replay.
