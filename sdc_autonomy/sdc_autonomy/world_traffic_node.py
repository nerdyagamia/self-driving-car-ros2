"""Simulated Urban Traffic Light & Crosswalk Pedestrian Environment Controller.

Controls:
  - Intersection traffic light (RED -> GREEN -> YELLOW -> RED automatic cycle,
    plus runtime override via /sdc/set_traffic_light service).
  - Crosswalk pedestrian who steps across the lane as the car approaches x = 32 m
    to exercise live LiDAR AEB emergency braking and smooth resume.
"""

from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from sdc_interfaces.srv import SetTrafficLight
from std_msgs.msg import Float64


class WorldTrafficNode(Node):
    def __init__(self) -> None:
        super().__init__('world_traffic_node')

        self._init_red_hold = float(self._param('initial_red_hold_s', 4.5))
        self._green_dur = float(self._param('green_duration_s', 12.0))
        self._yellow_dur = float(self._param('yellow_duration_s', 3.0))
        self._red_dur = float(self._param('red_duration_s', 7.0))
        self._ped_trigger_x = float(self._param('pedestrian_trigger_x', 24.5))
        self._ped_speed = float(self._param('pedestrian_cross_speed_mps', 1.15))
        self._ped_pause = float(self._param('pedestrian_lane_pause_s', 2.0))

        self._pub_r = self.create_publisher(Float64, '/sdc/traffic_light/red/cmd_pos', 10)
        self._pub_y = self.create_publisher(Float64, '/sdc/traffic_light/yellow/cmd_pos', 10)
        self._pub_g = self.create_publisher(Float64, '/sdc/traffic_light/green/cmd_pos', 10)
        self._pub_ped = self.create_publisher(Float64, '/sdc/pedestrian/cmd_pos', 10)

        self.create_subscription(Odometry, '/odom', self._odom_cb, 10)
        self.create_service(SetTrafficLight, '/sdc/set_traffic_light', self._handle_tl_srv)

        self._car_x = 0.0
        self._tl_override: str = 'auto'
        self._tl_state = 'red'
        self._tl_car_stopped_at: float = -1.0
        self._tl_state_start: float = -1.0

        # Pedestrian FSM: WAIT -> WALK_IN -> PAUSE_IN_LANE -> WALK_OUT -> DONE
        self._ped_state = 'WAIT'
        self._ped_pos = 0.0
        self._ped_pause_start = -1.0
        self._last_tick = -1.0

        self.create_timer(0.1, self._tick)
        self.get_logger().info('WorldTrafficNode ready (dynamic traffic light + crosswalk pedestrian).')

    def _param(self, name: str, default):
        self.declare_parameter(name, default)
        return self.get_parameter(name).value

    def _sim_now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _odom_cb(self, msg: Odometry) -> None:
        self._car_x = float(msg.pose.pose.position.x)

    def _handle_tl_srv(
        self, req: SetTrafficLight.Request, resp: SetTrafficLight.Response
    ) -> SetTrafficLight.Response:
        st = req.state.strip().lower()
        if st not in ('red', 'yellow', 'green', 'auto'):
            resp.success = False
            resp.message = f'Invalid state "{st}". Use red, yellow, green, or auto.'
            return resp
        self._tl_override = st
        if st != 'auto':
            self._tl_state = st
            self._tl_state_start = self._sim_now()
        resp.success = True
        resp.message = f'Traffic light set to {st.upper()}.'
        self.get_logger().info(resp.message)
        return resp

    def _publish_lamps(self, state: str) -> None:
        self._pub_r.publish(Float64(data=0.08 if state == 'red' else 0.0))
        self._pub_y.publish(Float64(data=0.08 if state == 'yellow' else 0.0))
        self._pub_g.publish(Float64(data=0.08 if state == 'green' else 0.0))

    def _update_traffic_light(self, now: float) -> None:
        if self._tl_override != 'auto':
            self._tl_state = self._tl_override
            return

        if self._tl_state_start < 0.0:
            self._tl_state = 'red'
            self._tl_state_start = now
            return

        # Hold RED while car approaches and waits at stop line, then switch to GREEN after hold time
        if self._tl_car_stopped_at < 0.0:
            if self._car_x >= 7.5:
                self._tl_car_stopped_at = now
                self.get_logger().info('Car approaching RED intersection — holding red before switching to GREEN.')
            return

        if self._tl_state == 'red':
            elapsed_since_approach = now - self._tl_car_stopped_at
            elapsed_state = now - self._tl_state_start
            if (elapsed_since_approach >= self._init_red_hold) and (elapsed_state >= self._init_red_hold):
                self._tl_state = 'green'
                self._tl_state_start = now
                self.get_logger().info('Traffic light switched: RED -> GREEN')
        elif self._tl_state == 'green':
            if (now - self._tl_state_start) >= self._green_dur:
                self._tl_state = 'yellow'
                self._tl_state_start = now
                self.get_logger().info('Traffic light switched: GREEN -> YELLOW')
        elif self._tl_state == 'yellow':
            if (now - self._tl_state_start) >= self._yellow_dur:
                self._tl_state = 'red'
                self._tl_state_start = now
                self._tl_car_stopped_at = now - self._init_red_hold + self._red_dur
                self.get_logger().info('Traffic light switched: YELLOW -> RED')

    def _update_pedestrian(self, now: float, dt: float) -> None:
        if self._ped_state == 'WAIT':
            if self._car_x >= self._ped_trigger_x:
                self._ped_state = 'WALK_IN'
                self.get_logger().info('Crosswalk pedestrian stepping into right driving lane!')
        elif self._ped_state == 'WALK_IN':
            self._ped_pos = min(2.30, self._ped_pos + self._ped_speed * dt)
            if self._ped_pos >= 2.30:
                self._ped_state = 'PAUSE_IN_LANE'
                self._ped_pause_start = now
        elif self._ped_state == 'PAUSE_IN_LANE':
            if (now - self._ped_pause_start) >= self._ped_pause:
                self._ped_state = 'WALK_OUT'
                self.get_logger().info('Crosswalk pedestrian clearing the lane...')
        elif self._ped_state == 'WALK_OUT':
            self._ped_pos = min(4.35, self._ped_pos + self._ped_speed * dt)
            if self._ped_pos >= 4.35:
                self._ped_state = 'DONE'
                self.get_logger().info('Crosswalk pedestrian safely crossed.')

        self._pub_ped.publish(Float64(data=float(self._ped_pos)))

    def _tick(self) -> None:
        now = self._sim_now()
        if now <= 0.0:
            return
        dt = max(0.02, min(0.25, now - self._last_tick)) if self._last_tick > 0.0 else 0.1
        self._last_tick = now

        self._update_traffic_light(now)
        self._publish_lamps(self._tl_state)
        self._update_pedestrian(now, dt)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = WorldTrafficNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
