#!/bin/bash

SESSION_UR5E_BRINGUP="ur5e_bringup"
PKG_DIR="./src/robot_controller/robot_controller"

# Check if the tmux session already exists
tmux has-session -t $SESSION_UR5E_BRINGUP 2>/dev/null

if [ $? != 0 ]; then
    # Create a new tmux session and run the commands in separate panes
    tmux new-session -d -s $SESSION_UR5E_BRINGUP
    
    tmux send-keys -t $SESSION_UR5E_BRINGUP "export PYTHONPATH=\"\${PYTHONPATH}:/home/kovan/USTA1.1/ros_workspace/src/robot_controller/robot_controller/\"" C-m    
    tmux send-keys -t $SESSION_UR5E_BRINGUP "cd ~/USTA1.1/ros_workspace/" C-m
    tmux send-keys -t $SESSION_UR5E_BRINGUP "source install/setup.bash" C-m
    tmux send-keys -t $SESSION_UR5E_BRINGUP "ros2 run robot_controller experiment_optitrack"
    
    tmux split-window -v -t $SESSION_UR5E_BRINGUP
    
    tmux send-keys -t $SESSION_UR5E_BRINGUP "export PYTHONPATH=\"\${PYTHONPATH}:/home/kovan/USTA1.1/ros_workspace/src/robot_controller/robot_controller/\"" C-m 
    tmux send-keys -t $SESSION_UR5E_BRINGUP "conda activate head_detector_env" C-m
    tmux send-keys -t $SESSION_UR5E_BRINGUP "cd ~/USTA1.1/ros_workspace/" C-m
    tmux send-keys -t $SESSION_UR5E_BRINGUP "source install/setup.bash" C-m
    tmux send-keys -t $SESSION_UR5E_BRINGUP "python install/robot_controller/lib/robot_controller/head_detector"
    sleep 2

    tmux split-window -h -t $SESSION_UR5E_BRINGUP

    tmux send-keys -t $SESSION_UR5E_BRINGUP "ros2 launch ur_robot_driver ur5e.launch.py ur_type:=ur5e robot_ip:=192.168.1.102 kinematics_params_file:=\"/home/kovan/USTA1.1/bringup/config/ur5e_calibration.yaml\"" C-m
    sleep 2
    
    tmux split-window -h -t $SESSION_UR5E_BRINGUP
    
    tmux send-keys -t $SESSION_UR5E_BRINGUP "cd ~/USTA1.1/ros_workspace/" C-m
    tmux send-keys -t $SESSION_UR5E_BRINGUP "source install/setup.bash" C-m
    tmux send-keys -t $SESSION_UR5E_BRINGUP "colcon build"
    
    tmux split-window -h -t $SESSION_UR5E_BRINGUP
    
    tmux send-keys -t $SESSION_UR5E_BRINGUP "cd ~/USTA1.1/ros_workspace/" C-m
    tmux send-keys -t $SESSION_UR5E_BRINGUP "source install/setup.bash" C-m
    tmux send-keys -t $SESSION_UR5E_BRINGUP "ros2 run static_transforms static_tf_broadcaster" C-m 
    
    tmux resize-pane -t 0 -y 95% 

    tmux select-pane -t 0
    tmux split-window -h -t $SESSION_UR5E_BRINGUP

    tmux send-keys -t $SESSION_UR5E_BRINGUP "export PYTHONPATH=\"\${PYTHONPATH}:/home/kovan/USTA1.1/ros_workspace/src/robot_controller/robot_controller/\"" C-m 
    tmux send-keys -t $SESSION_UR5E_BRINGUP "cd ~/USTA1.1/ros_workspace/" C-m
    tmux send-keys -t $SESSION_UR5E_BRINGUP "source install/setup.bash" C-m
    tmux send-keys -t $SESSION_UR5E_BRINGUP "ros2 run robot_controller transform_controller --ros-args --params-file $PKG_DIR/head_detector/params/tc_head.yaml"
    
    tmux split-window -h -t $SESSION_UR5E_BRINGUP

    tmux send-keys -t $SESSION_UR5E_BRINGUP "cd ~/USTA1.1/ros_workspace/" C-m
    tmux send-keys -t $SESSION_UR5E_BRINGUP "source install/setup.bash" C-m
    tmux send-keys -t $SESSION_UR5E_BRINGUP "ros2 launch robot_controller realsense_launch_both.py"

    tmux split-window -v -l 99% -t $SESSION_UR5E_BRINGUP

    tmux send-keys -t $SESSION_UR5E_BRINGUP "export PYTHONPATH=\"\${PYTHONPATH}:/home/kovan/USTA1.1/ros_workspace/src/robot_controller/robot_controller/\"" C-m    
    tmux send-keys -t $SESSION_UR5E_BRINGUP "cd ~/USTA1.1/ros_workspace/" C-m
    tmux send-keys -t $SESSION_UR5E_BRINGUP "source install/setup.bash" C-m
    tmux send-keys -t $SESSION_UR5E_BRINGUP "ros2 run robot_controller video_recorder --ros-args --params-file $PKG_DIR/data_collection/params/wrist_video.yaml"

    tmux split-window -v -t $SESSION_UR5E_BRINGUP

    tmux send-keys -t $SESSION_UR5E_BRINGUP "export PYTHONPATH=\"\${PYTHONPATH}:/home/kovan/USTA1.1/ros_workspace/src/robot_controller/robot_controller/\"" C-m 
    tmux send-keys -t $SESSION_UR5E_BRINGUP "cd ~/USTA1.1/ros_workspace/" C-m
    tmux send-keys -t $SESSION_UR5E_BRINGUP "source install/setup.bash" C-m
    tmux send-keys -t $SESSION_UR5E_BRINGUP "ros2 run robot_controller video_recorder --ros-args --params-file $PKG_DIR/data_collection/params/overhead_video.yaml"

    tmux select-pane -t 1

    tmux split-window -v -t $SESSION_UR5E_BRINGUP

    tmux send-keys -t $SESSION_UR5E_BRINGUP "export PYTHONPATH=\"\${PYTHONPATH}:/home/kovan/USTA1.1/ros_workspace/src/robot_controller/robot_controller/\"" C-m    
    tmux send-keys -t $SESSION_UR5E_BRINGUP "cd ~/USTA1.1/ros_workspace/" C-m
    tmux send-keys -t $SESSION_UR5E_BRINGUP "source install/setup.bash" C-m
    tmux send-keys -t $SESSION_UR5E_BRINGUP "ros2 run robot_controller watchdog" C-m


    tmux resize-pane -t 2 -y 90%
    
fi
# Attach to the tmux session
tmux set -g mouse on 

tmux bind -n C-w kill-session -t $SESSION_UR5E_BRINGUP

tmux attach-session -t $SESSION_UR5E_BRINGUP
