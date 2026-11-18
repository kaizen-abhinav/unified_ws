std_msgs/Header header
bool valid
float64 cross_track_error   # meters at front axle (+ = lane center is left of ego)
float64 heading_error       # radians (+ = lane curves/angles left relative to ego)
float64 curvature           # 1/m (approx 2 * c2)
float64[3] poly_coeffs      # [c0, c1, c2] for y(x) = c0 + c1*x + c2*x^2 in base_link (+x fwd, +y left)
