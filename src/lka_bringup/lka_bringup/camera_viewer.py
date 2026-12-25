import time
import threading
import numpy as np
import pygame
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image


class CameraViewerNode(Node):
    def __init__(self):
        super().__init__("camera_viewer")
        self.declare_parameter("image_topic", "/carla/hero/rgb_front/image")
        self.declare_parameter("window_width", 960)
        self.declare_parameter("window_height", 540)

        topic = self.get_parameter("image_topic").get_parameter_value().string_value
        self.win_w = self.get_parameter("window_width").get_parameter_value().integer_value
        self.win_h = self.get_parameter("window_height").get_parameter_value().integer_value

        self._lock = threading.Lock()
        self._latest_rgb = None
        self._last_rx_time = 0.0
        self._frame_seq = 0
        self._fps = 0.0

        self.sub = self.create_subscription(Image, topic, self._image_cb, 1)
        self.get_logger().info(f"Pygame camera viewer listening on {topic}")

    def _image_cb(self, msg: Image):
        now = time.monotonic()
        channels = 4 if msg.encoding in ("bgra8", "rgba8") else 3
        frame = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, channels))

        if msg.encoding in ("bgr8", "bgra8"):
            rgb = frame[:, :, :3][:, :, ::-1]
        else:
            rgb = frame[:, :, :3]

        with self._lock:
            if self._last_rx_time > 0.0:
                dt = now - self._last_rx_time
                if dt > 0.0:
                    self._fps = 0.85 * self._fps + 0.15 * (1.0 / dt)
            self._last_rx_time = now
            self._frame_seq += 1
            self._latest_rgb = rgb

    def get_frame(self):
        with self._lock:
            stale = (time.monotonic() - self._last_rx_time) > 5.0
            if stale:
                return None, self._fps, -1
            return self._latest_rgb, self._fps, self._frame_seq


def main(args=None):
    rclpy.init(args=args)
    node = CameraViewerNode()

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    pygame.init()
    screen = pygame.display.set_mode((node.win_w, node.win_h))
    topic_name = node.get_parameter("image_topic").get_parameter_value().string_value
    pygame.display.set_caption(f"CARLA Stream ({topic_name})")
    font = pygame.font.SysFont("monospace", 20, bold=True)
    clock = pygame.time.Clock()

    last_seq = -2
    running = True
    try:
        while running and rclpy.ok():
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

            frame, fps, seq = node.get_frame()
            if seq != last_seq:
                last_seq = seq
                if frame is not None:
                    surf = pygame.surfarray.make_surface(np.swapaxes(frame, 0, 1))
                    if surf.get_size() != (node.win_w, node.win_h):
                        surf = pygame.transform.smoothscale(surf, (node.win_w, node.win_h))
                    screen.blit(surf, (0, 0))
                    hud = font.render(
                        f"LIVE | {frame.shape[1]}x{frame.shape[0]} | {fps:.1f} FPS",
                        True,
                        (0, 255, 120),
                    )
                    screen.blit(hud, (14, 12))
                else:
                    screen.fill((20, 24, 30))
                    msg_surf = font.render(
                        "Waiting for CARLA bridge camera stream...", True, (220, 220, 220)
                    )
                    rect = msg_surf.get_rect(center=(node.win_w // 2, node.win_h // 2))
                    screen.blit(msg_surf, rect)
                pygame.display.flip()

            clock.tick(30)
    except KeyboardInterrupt:
        pass
    finally:
        pygame.quit()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
