# Missed-fall audit (hard-negative TCN, out-of-fold, preset {'alarm_on': 'falling', 'enter_fall_prob': 0.92, 'ema_alpha': 0.65, 'confirm_frames': 8})

Window: 3.0s before to 4.0s after each marked fall. Counts are detector calls (video frames).

| Fall | Raw peak | Raw frames >= thr (longest run) | EMA peak | EMA frames >= thr (longest run) | Counter peak / needed | Track ids in window | Pose gaps > 0.25 s | Cause |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| fall_right_1 #4 | 0.780 | 0 | 0.678 | 0 | 8/8 | 2 | 0 (longest 0.00s) | an alarm fired 3.6s before the marked fall time, just outside the match window (counted as a false alarm), and the person was still FALLING/FALLEN |
| fall_slide_chair_1 #3 | 0.873 | 0 | 0.785 | 0 | 0/8 | 3 | 7 (longest 0.69s) | model never reached 0.92 (raw peak 0.873) |
| fall_slide_chair_1 #5 | 0.998 | 4 | 0.984 | 2 | 2/8 | 3 | 5 (longest 0.33s) | EMA >= 0.92 for at most 2 consecutive frame(s); the confirmation counter peaked at 2 of 8 |
| fall_slide_chair_1 #6 | 0.930 | 1 | 0.811 | 0 | 0/8 | 2 | 0 (longest 0.00s) | raw probability reached 0.92 for 1 frame(s), but smoothing kept the EMA below it (EMA peak 0.811) |
| fall_forward_1 #3 | 0.843 | 0 | 0.830 | 0 | 0/8 | 2 | 0 (longest 0.00s) | model never reached 0.92 (raw peak 0.843) |
| fall_forward_1 #4 | 0.936 | 2 | 0.929 | 2 | 2/8 | 1 | 1 (longest 0.69s) | EMA >= 0.92 for at most 2 consecutive frame(s); the confirmation counter peaked at 2 of 8 |
| fall_left_1 #1 | 0.885 | 0 | 0.874 | 0 | 0/8 | 2 | 4 (longest 1.42s) | model never reached 0.92 (raw peak 0.885) |