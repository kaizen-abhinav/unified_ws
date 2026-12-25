#!/usr/bin/env python3
import csv
import os
import re
import subprocess
import time
from collections import deque
from datetime import datetime

import numpy as np
import psutil
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Float32MultiArray, Int32, String
from lka_msgs.msg import AebCommand, LaneState

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def read_linux_meminfo():
    info = {}
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    val_kb = float(parts[1].strip().split()[0])
                    info[parts[0].strip()] = val_kb / 1024.0  # MiB
    except Exception:
        pass
    return info


def get_cpu_cache_summary():
    caches = []
    base = "/sys/devices/system/cpu/cpu0/cache"
    if os.path.isdir(base):
        for idx in sorted(os.listdir(base)):
            p = os.path.join(base, idx)
            try:
                lvl = open(os.path.join(p, "level")).read().strip()
                ctype = open(os.path.join(p, "type")).read().strip()
                size = open(os.path.join(p, "size")).read().strip()
                caches.append(f"L{lvl}({ctype[0]}):{size}")
            except Exception:
                continue
    return " | ".join(caches) if caches else "N/A"


try:
    import pynvml as _pynvml

    _pynvml.nvmlInit()
    _NVML_HANDLE = _pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:
    _pynvml = None
    _NVML_HANDLE = None


def query_nvidia_gpu():
    if _NVML_HANDLE is not None:
        try:
            util = _pynvml.nvmlDeviceGetUtilizationRates(_NVML_HANDLE)
            mem = _pynvml.nvmlDeviceGetMemoryInfo(_NVML_HANDLE)
            temp = _pynvml.nvmlDeviceGetTemperature(_NVML_HANDLE, _pynvml.NVML_TEMPERATURE_GPU)
            power_mw = _pynvml.nvmlDeviceGetPowerUsage(_NVML_HANDLE)
            return {
                "gpu_util": float(util.gpu),
                "mem_ctrl_util": float(util.memory),
                "vram_used_mb": mem.used / (1024.0 * 1024.0),
                "vram_total_mb": mem.total / (1024.0 * 1024.0),
                "gpu_temp_c": float(temp),
                "gpu_power_w": power_mw / 1000.0,
            }
        except Exception:
            pass
    try:
        out = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,utilization.memory,"
                    "memory.used,memory.total,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                timeout=0.3,
            )
            .decode()
            .strip()
        )
        vals = [float(x.strip()) for x in out.split(",")]
        return {
            "gpu_util": vals[0],
            "mem_ctrl_util": vals[1],
            "vram_used_mb": vals[2],
            "vram_total_mb": vals[3],
            "gpu_temp_c": vals[4],
            "gpu_power_w": vals[5],
        }
    except Exception:
        return {
            "gpu_util": 0.0,
            "mem_ctrl_util": 0.0,
            "vram_used_mb": 0.0,
            "vram_total_mb": 0.0,
            "gpu_temp_c": 0.0,
            "gpu_power_w": 0.0,
        }


class BenchmarkLoggerNode(Node):
    def __init__(self):
        super().__init__("benchmark_logger_node")
        self.rmw_name = os.environ.get("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp")
        self.run_tag = self.declare_parameter("run_tag", self.rmw_name).value

        out_root = os.path.expanduser("~/lka_ws/benchmarks")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = os.path.join(out_root, f"{self.run_tag}_{ts}")
        os.makedirs(self.run_dir, exist_ok=True)
        self.csv_path = os.path.join(self.run_dir, "metrics.csv")

        self.start_wall = time.monotonic()
        self.prev_ctx = psutil.cpu_stats().ctx_switches
        self.prev_time = self.start_wall
        self.cache_topo = get_cpu_cache_summary()

        # Rolling arrival timestamps for Hz & transport latency
        self.img_times = deque(maxlen=100)
        self.lane_times = deque(maxlen=100)
        self.det_times = deque(maxlen=100)
        self.aeb_times = deque(maxlen=100)

        self.cam_transport_ms = deque(maxlen=40)
        self.latest_sim_s = 0.0
        self.det_infer_ms = 0.0
        self.det_fps = 0.0
        self.cte_m = 0.0
        self.heading_err_rad = 0.0
        self.curvature = 0.0
        self.aeb_state = 0
        self.aeb_brake = 0.0
        self.tl_state = 0
        self.ros_rss_mb = 0.0

        # Subscriptions (no raw 3.69 MB camera sub; latency comes from LaneState header stamp)
        self.create_subscription(Clock, "/clock", self._on_clock, qos_profile_sensor_data)
        self.create_subscription(LaneState, "/lka/lane_state", self._on_lane, 10)
        self.create_subscription(Float32MultiArray, "/lka/detected_objects", self._on_det, 10)
        self.create_subscription(String, "/lka/detected_labels", self._on_labels, 10)
        self.create_subscription(AebCommand, "/lka/aeb_cmd", self._on_aeb, 10)
        self.create_subscription(Int32, "/lka/vision_tl_state", self._on_tl, 10)

        self.fields = [
            "elapsed_s",
            "rmw",
            "cpu_total_pct",
            "cpu_max_core_pct",
            "ctx_switches_per_s",
            "ram_used_gb",
            "ram_avail_gb",
            "page_cache_gb",
            "buffers_gb",
            "shm_used_mb",
            "swap_used_mb",
            "ros_nodes_rss_mb",
            "gpu_util_pct",
            "gpu_mem_ctrl_pct",
            "vram_used_mb",
            "gpu_temp_c",
            "gpu_power_w",
            "cam_hz",
            "lane_hz",
            "det_hz",
            "aeb_hz",
            "cam_transport_ms",
            "det_infer_ms",
            "cte_m",
            "heading_err_rad",
            "curvature",
            "aeb_state",
            "aeb_brake",
            "tl_state",
        ]
        self.csv_file = open(self.csv_path, "w", newline="")
        self.writer = csv.DictWriter(self.csv_file, fieldnames=self.fields)
        self.writer.writeheader()
        self.rows = []

        self.timer = self.create_timer(0.5, self._sample)
        self.get_logger().info(
            f"Benchmark logger active | RMW={self.rmw_name} "
            f"| Cache=[{self.cache_topo}] -> {self.run_dir}"
        )

    def _on_clock(self, msg: Clock):
        self.latest_sim_s = msg.clock.sec + msg.clock.nanosec * 1e-9

    def _on_lane(self, msg: LaneState):
        now_wall = time.monotonic()
        self.lane_times.append(now_wall)
        self.img_times.append(now_wall)
        stamp_sec = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        ref_now = (
            self.latest_sim_s
            if self.latest_sim_s > 0.0
            else (self.get_clock().now().nanoseconds * 1e-9)
        )
        if stamp_sec > 0.0 and ref_now >= stamp_sec:
            diff_ms = (ref_now - stamp_sec) * 1000.0
            if diff_ms <= 30000.0:
                self.cam_transport_ms.append(diff_ms)
        for attr in ("cte", "lateral_error", "cross_track_error", "cte_m"):
            if hasattr(msg, attr):
                self.cte_m = float(getattr(msg, attr))
                break
        for attr in ("heading_error", "heading_err", "yaw_error", "heading_error_rad"):
            if hasattr(msg, attr):
                self.heading_err_rad = float(getattr(msg, attr))
                break
        if hasattr(msg, "curvature"):
            self.curvature = float(msg.curvature)

    def _on_det(self, _msg: Float32MultiArray):
        self.det_times.append(time.monotonic())

    def _on_labels(self, msg: String):
        m_ms = re.search(r"(\d+(?:\.\d+)?)\s*ms", msg.data)
        if m_ms:
            self.det_infer_ms = float(m_ms.group(1))

    def _on_aeb(self, msg: AebCommand):
        self.aeb_times.append(time.monotonic())
        for attr in ("state", "aeb_state", "mode"):
            if hasattr(msg, attr):
                self.aeb_state = int(getattr(msg, attr))
                break
        for attr in ("brake_cmd", "brake", "brake_ratio", "decel_cmd"):
            if hasattr(msg, attr):
                self.aeb_brake = float(getattr(msg, attr))
                break

    def _on_tl(self, msg: Int32):
        self.tl_state = int(msg.data)

    @staticmethod
    def _calc_hz(dq):
        if len(dq) < 2:
            return 0.0
        dt = dq[-1] - dq[0]
        return (len(dq) - 1) / dt if dt > 1e-4 else 0.0

    def _ros_process_rss_mb(self):
        """Measure PSS (proportional set size) so shared CUDA/TRT pages aren't double-counted."""
        total_mb = 0.0
        for p in psutil.process_iter(["pid", "cmdline", "memory_info"]):
            try:
                cmd = " ".join(p.info["cmdline"] or [])
                if not any(k in cmd for k in ["lka_", "rmw_zenohd", "carla_ros_bridge"]):
                    continue
                pss_kb = None
                try:
                    with open(f"/proc/{p.info['pid']}/smaps_rollup", "r") as f:
                        for line in f:
                            if line.startswith("Pss:"):
                                pss_kb = float(line.split()[1])
                                break
                except OSError:
                    pss_kb = None
                if pss_kb is not None:
                    total_mb += pss_kb / 1024.0
                else:
                    total_mb += p.info["memory_info"].rss / (1024.0 * 1024.0)
            except Exception:
                continue
        return total_mb

    def _sample(self):
        now = time.monotonic()
        dt = max(now - self.prev_time, 1e-3)
        per_core = psutil.cpu_percent(percpu=True)
        cpu_total = float(np.mean(per_core)) if per_core else 0.0
        cpu_max = float(np.max(per_core)) if per_core else 0.0

        ctx_now = psutil.cpu_stats().ctx_switches
        ctx_rate = (ctx_now - self.prev_ctx) / dt
        self.prev_ctx = ctx_now
        self.prev_time = now

        vm = psutil.virtual_memory()
        sw = psutil.swap_memory()
        mi = read_linux_meminfo()
        shm_mb = (
            psutil.disk_usage("/dev/shm").used / (1024.0 * 1024.0)
            if os.path.exists("/dev/shm")
            else 0.0
        )
        gpu = query_nvidia_gpu()

        row = {
            "elapsed_s": round(now - self.start_wall, 2),
            "rmw": self.rmw_name,
            "cpu_total_pct": round(cpu_total, 2),
            "cpu_max_core_pct": round(cpu_max, 2),
            "ctx_switches_per_s": round(ctx_rate, 1),
            "ram_used_gb": round((vm.total - vm.available) / (1024.0**3), 3),
            "ram_avail_gb": round(vm.available / (1024.0**3), 3),
            "page_cache_gb": round(mi.get("Cached", 0.0) / 1024.0, 3),
            "buffers_gb": round(mi.get("Buffers", 0.0) / 1024.0, 3),
            "shm_used_mb": round(shm_mb, 2),
            "swap_used_mb": round(sw.used / (1024.0 * 1024.0), 1),
            "ros_nodes_rss_mb": round(self._ros_process_rss_mb(), 1),
            "gpu_util_pct": gpu["gpu_util"],
            "gpu_mem_ctrl_pct": gpu["mem_ctrl_util"],
            "vram_used_mb": gpu["vram_used_mb"],
            "gpu_temp_c": gpu["gpu_temp_c"],
            "gpu_power_w": gpu["gpu_power_w"],
            "cam_hz": round(self._calc_hz(self.img_times), 2),
            "lane_hz": round(self._calc_hz(self.lane_times), 2),
            "det_hz": round(self._calc_hz(self.det_times), 2),
            "aeb_hz": round(self._calc_hz(self.aeb_times), 2),
            "cam_transport_ms": round(
                float(np.mean(self.cam_transport_ms)) if self.cam_transport_ms else 0.0, 2
            ),
            "det_infer_ms": round(self.det_infer_ms, 2),
            "cte_m": round(self.cte_m, 4),
            "heading_err_rad": round(self.heading_err_rad, 4),
            "curvature": round(self.curvature, 5),
            "aeb_state": self.aeb_state,
            "aeb_brake": round(self.aeb_brake, 3),
            "tl_state": self.tl_state,
        }
        self.writer.writerow(row)
        self.csv_file.flush()
        self.rows.append(row)

    def generate_plots(self):
        self.csv_file.close()
        if len(self.rows) < 3:
            self.get_logger().warn("Not enough samples to plot.")
            return

        t = np.array([r["elapsed_s"] for r in self.rows])
        plt.style.use("dark_background")

        # 1. Hardware & Memory / Cache / VRAM Dashboard
        fig, axs = plt.subplots(3, 2, figsize=(15, 11), sharex=True)
        fig.suptitle(
            f"System Hardware Benchmark — {self.run_tag} ({self.cache_topo})",
            fontsize=13,
            fontweight="bold",
        )

        axs[0, 0].plot(
            t, [r["cpu_total_pct"] for r in self.rows], label="CPU Mean %", color="#38bdf8"
        )
        axs[0, 0].plot(
            t,
            [r["cpu_max_core_pct"] for r in self.rows],
            label="Peak Core %",
            color="#f472b6",
            alpha=0.8,
        )
        axs[0, 0].set_ylabel("CPU (%)")
        axs[0, 0].legend()
        axs[0, 0].grid(alpha=0.2)

        axs[0, 1].plot(
            t,
            [r["ctx_switches_per_s"] for r in self.rows],
            label="Context Switches/s",
            color="#fbbf24",
        )
        axs[0, 1].set_ylabel("Ctx Switches/s")
        axs[0, 1].legend()
        axs[0, 1].grid(alpha=0.2)

        axs[1, 0].plot(
            t, [r["ram_used_gb"] for r in self.rows], label="Active RAM Used (GB)", color="#34d399"
        )
        axs[1, 0].plot(
            t,
            [r["page_cache_gb"] for r in self.rows],
            label="Linux Page Cache (GB)",
            color="#a78bfa",
        )
        axs[1, 0].plot(
            t, [r["buffers_gb"] for r in self.rows], label="Kernel Buffers (GB)", color="#60a5fa"
        )
        axs[1, 0].set_ylabel("Memory (GB)")
        axs[1, 0].legend()
        axs[1, 0].grid(alpha=0.2)

        axs[1, 1].plot(
            t,
            [r["shm_used_mb"] for r in self.rows],
            label="/dev/shm Shared Mem (MB)",
            color="#f97316",
        )
        axs[1, 1].plot(
            t,
            [r["ros_nodes_rss_mb"] for r in self.rows],
            label="ROS Nodes PSS (MB)",
            color="#22d3ee",
        )
        axs[1, 1].set_ylabel("MB")
        axs[1, 1].legend()
        axs[1, 1].grid(alpha=0.2)

        axs[2, 0].plot(
            t, [r["vram_used_mb"] for r in self.rows], label="RTX 4050 VRAM (MB)", color="#fb7185"
        )
        axs[2, 0].set_ylabel("VRAM (MB)")
        axs[2, 0].set_xlabel("Time (s)")
        axs[2, 0].legend()
        axs[2, 0].grid(alpha=0.2)

        axs[2, 1].plot(
            t, [r["gpu_util_pct"] for r in self.rows], label="GPU Core %", color="#4ade80"
        )
        axs[2, 1].plot(
            t, [r["gpu_mem_ctrl_pct"] for r in self.rows], label="VRAM Bus %", color="#facc15"
        )
        axs[2, 1].plot(t, [r["gpu_power_w"] for r in self.rows], label="Power (W)", color="#c084fc")
        axs[2, 1].set_ylabel("GPU / Power")
        axs[2, 1].set_xlabel("Time (s)")
        axs[2, 1].legend()
        axs[2, 1].grid(alpha=0.2)

        plt.tight_layout()
        plt.savefig(os.path.join(self.run_dir, "hardware_resources.png"), dpi=160)
        plt.close(fig)

        # 2. Middleware Latency, Topic Hz & Autonomy Control Plot
        fig, axs = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
        fig.suptitle(
            f"ROS 2 Middleware & Autonomy Control — {self.run_tag}", fontsize=13, fontweight="bold"
        )

        axs[0].plot(
            t,
            [r["cam_transport_ms"] for r in self.rows],
            label="Camera Transport Latency (ms)",
            color="#38bdf8",
        )
        axs[0].plot(
            t,
            [r["det_infer_ms"] for r in self.rows],
            label="RT-DETR Inference Latency (ms)",
            color="#f472b6",
        )
        axs[0].set_ylabel("Latency (ms)")
        axs[0].legend()
        axs[0].grid(alpha=0.2)

        axs[1].plot(t, [r["cam_hz"] for r in self.rows], label="Camera Hz", color="#34d399")
        axs[1].plot(t, [r["lane_hz"] for r in self.rows], label="LaneState Hz", color="#fbbf24")
        axs[1].plot(t, [r["det_hz"] for r in self.rows], label="Detections Hz", color="#a78bfa")
        axs[1].plot(t, [r["aeb_hz"] for r in self.rows], label="AEB Hz", color="#fb7185")
        axs[1].set_ylabel("Topic Rate (Hz)")
        axs[1].legend()
        axs[1].grid(alpha=0.2)

        axs[2].plot(
            t, [r["cte_m"] for r in self.rows], label="Cross-Track Error (m)", color="#22d3ee"
        )
        axs[2].plot(t, [r["aeb_brake"] for r in self.rows], label="AEB Brake Cmd", color="#ef4444")
        axs[2].set_ylabel("CTE (m) / Brake")
        axs[2].set_xlabel("Time (s)")
        axs[2].legend()
        axs[2].grid(alpha=0.2)

        plt.tight_layout()
        plt.savefig(os.path.join(self.run_dir, "middleware_and_control.png"), dpi=160)
        plt.close(fig)
        print(f"[BenchmarkLogger] Saved CSV and PNG plots to: {self.run_dir}")


def main(args=None):
    rclpy.init(args=args)
    node = BenchmarkLoggerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.generate_plots()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
