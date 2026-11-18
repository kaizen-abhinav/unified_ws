std_msgs/Header header
bool active
float32 brake               # 0.0 to 1.0
float32 obstacle_distance   # meters (corridor-filtered)
float32 relative_speed      # m/s (positive = closing)
uint8 state                 # 0=NORMAL, 1=PRE_BRAKE, 2=FULL_AEB, 3=STANDSTILL_HOLD
