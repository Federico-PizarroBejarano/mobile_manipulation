cmake_minimum_required(VERSION 3.0.2)
project(mm_run)

find_package(
  catkin REQUIRED
  COMPONENTS
    rospy
    std_msgs
    message_generation
)

catkin_python_setup()

add_message_files(FILES MpcPlan.msg)

generate_messages(DEPENDENCIES std_msgs)

catkin_package(CATKIN_DEPENDS rospy std_msgs message_runtime)

## Mark executable scripts (Python etc.) for installation
## in contrast to setup.py, you can choose the destination
catkin_install_python(
  PROGRAMS
    src/mm_run/scripts/experiment.py
    src/mm_run/scripts/mpsf_experiment.py
    src/mm_run/scripts/run_scenario_tests.py
    src/mm_run/scripts/compute_path_coverage.py
    src/mm_run/scripts/test_joystick.py
    src/mm_run/scripts/export_teleop_to_lerobot.py
    src/mm_run/scripts/eval_act_smoke.py
    src/mm_run/scripts/backup_base.py
    src/mm_run/scripts/run_hardware_act_sweep.py
    src/mm_run/scripts/run_hardware_collect.py
    src/mm_run/nodes/sim_ros.py
    src/mm_run/nodes/mpc_ros.py
    src/mm_run/nodes/low_level_cmd_node.py
    src/mm_run/nodes/mpsf_ros.py
    src/mm_run/nodes/direct_teleop_ros.py
    src/mm_run/nodes/rl_teleop_ros.py
    src/mm_run/nodes/act_teleop_ros.py
    src/mm_run/nodes/act_ee_mpsf_ros.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
