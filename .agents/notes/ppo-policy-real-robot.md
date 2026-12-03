# PPO policy on the real Balancio: what to add if it doesn't balance well

Written 2026-12-02, branch `feat/ppo-policy`.

## Where the policy stands

- Best policy so far: `build/ppo/ekfb_s0.txt`, trained with the IMU-only EKF in the loop and
  gearbox backlash up to ±0.06 rad. `build/` is not in git; to train it again:
  `train_ppo <balancio.yaml> build/ppo/ekfb_s0.txt 50 0 0.06 1` (50 million steps, seed 0).
- It runs in Gazebo with `controller:=policy policy_file:=<file>`. Its cost stays at 0.74 to
  0.76 for backlash from 0 to ±0.08 rad, against 0.67 to 0.74 for the NMPC with `r_rate` 16.
- The network has 4,994 weights (10 inputs, two layers of 64, 2 outputs), about 20 KB as
  floats. On the ESP32 it needs the EKF but none of acados, HPIPM or BLASFEO.

## Why it may not balance well on the real robot

Training randomises only the plant parameters (±15 %) and the backlash. The real robot has
more than that, and the policy is weaker than the NMPC on each of these (`monte_carlo`, test
set, EKF in the loop, median cost, NMPC with `r_rate` 2 against the policy):

| Not in training | Tested at | NMPC | Policy |
|---|---|---|---|
| Dead zone of the motors | 0.1 of duty | 0.52 | 0.61 |
| IMU pitch offset | up to 0.03 rad | 0.30 | 0.41 |
| Battery sag | 20 % | 0.35 | 0.41 |
| Plant parameters further off | ±25 % | 0.34 | 0.39, 2 falls of 500 |
| All of the above with 10 ms delay and ±0.03 rad backlash | | 0.93, 2 falls | 1.12, 7 falls |

Also:

- The motor numbers in `balancio.yaml` are not measured. The simulator, Gazebo, the EKF, the
  NMPC and the training all use the same motor equation and the same file, so none of them
  checks the others.
- Gazebo's motors have no friction and no dead zone. TT motors on an L298N usually need a
  fair amount of duty before they turn; near upright the policy's corrections are small, so
  expect it to rock back and forth.
- Loop delay is not in training. On the ESP32 it should be small (IMU read and PWM in the
  same task), so it comes last.

## What to add to the training, in this order

`monte_carlo` already simulates all of these (`deadzone=`, `pitch_bias=`, `sag=`, `delay=`,
`spread=`); the work is to draw them per plant or per episode in `train_ppo.cpp`, where the
plants are made and the environments reset.

1. Dead zone: a random value per plant, applied to the duty before the plant step, as the
   `motor` lambda in `monte_carlo.cpp` does. Or measure it on the robot, cancel most of it in
   firmware (add the offset to the duty) and randomise only what is left.
2. IMU pitch offset: a random value per episode, passed as the `bias` of `feed_imu`
   (`tools/imu.hpp`).
3. Wider motor spread: ±25 % or more on `max_torque` and `motor_no_load_speed`, plus battery
   sag, until the real motors are identified.
4. Delay: only if the firmware measures more than a few milliseconds from IMU sample to PWM.
   The plant then has to step at dt/4 as in `monte_carlo.cpp` (`SUB`).

After each addition: train several seeds, pick one on the validation set (`seed=1`), report
on the test set (`seed=2`), and compare with the NMPC under the same options.

## With the robot at hand

- Measure stall torque, no-load speed, dead zone and gearbox free play (already in `TODO.md`),
  put them in `balancio.yaml` and narrow the training ranges around them.
- Measure the IMU mounting offset at start-up and subtract it, instead of asking the policy
  to cope with it.
- If it balances but rocks: dead zone first, then backlash larger than ±0.08 rad.
- If it falls when driving: lower `max_speed` and `max_yaw_rate`. Both controllers fall at
  0.6 m/s in Gazebo because the motors saturate; 0.4 m/s and 2 rad/s were safe there.

## Other ideas, not tried

- Give the policy the last few observations instead of one, so it can infer the dead zone and
  the motor strength of the robot it is on.
- Reward term on the duty step, if the real motors chatter more than the simulated ones.
