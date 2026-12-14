"""Select and monitor Linux CPU allocations for the multi-precision experiment."""

from collections import defaultdict
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

from llm_assets import atomic_json, log


def read(path):
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError:
        return ""


def cpu_list(spec):
    cpus = set()
    for part in spec.split(","):
        low, sep, high = part.strip().partition("-")
        first, last = int(low), int(high if sep else low)
        if first < 0 or last < first or last >= 1024:
            raise ValueError(f"Invalid CPU range {part}")
        cpus.update(range(first, last + 1))
    return sorted(cpus)


def proc_status(path):
    return dict(line.split(":", 1) for line in read(path).splitlines() if ":" in line)


def inventory():
    raw = subprocess.check_output(["lscpu", "-e=CPU,CORE,SOCKET,NODE,ONLINE"], text=True,
                                  env={**os.environ, "LC_ALL": "C"})
    allowed = sorted(os.sched_getaffinity(0))
    cgroups = read("/proc/self/cgroup")
    cpusets = {}
    for entry in cgroups.splitlines():
        _, controllers, path = entry.split(":", 2)
        if not controllers or "cpuset" in controllers.split(","):
            base = Path("/sys/fs/cgroup") / ("cpuset" if controllers else "")
            for directory in (base / path.lstrip("/"), base):
                for name in ("cpuset.cpus.effective", "cpuset.effective_cpus", "cpuset.cpus"):
                    value = read(directory / name).strip()
                    if value:
                        cpusets[str(directory / name)] = value
    status_mask = proc_status("/proc/self/status").get("Cpus_allowed_list", "").strip()
    topology = {}
    for line in raw.splitlines()[1:]:
        cpu, core, socket, node, online = line.split()
        if online.lower() not in {"yes", "y", "1"}:
            continue
        cpu = int(cpu)
        sibling_text = read(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").strip()
        topology[cpu] = {"core": int(core) if core.isdecimal() else None,
                         "socket": int(socket) if socket.isdecimal() else None,
                         "node": int(node) if node.isdecimal() else None,
                         "siblings": cpu_list(sibling_text) if sibling_text else [cpu]}
    cores = defaultdict(list)
    for cpu, entry in topology.items():
        if entry["core"] is not None and entry["socket"] is not None:
            cores[entry["socket"], entry["core"]].append(cpu)
    for entry in topology.values():
        if len(entry["siblings"]) == 1 and (entry["socket"], entry["core"]) in cores:
            entry["siblings"] = cores[entry["socket"], entry["core"]]
    # The effective affinity and status masks already include the kernel's cgroup restrictions.
    effective = set(allowed) & set(topology)
    if status_mask:
        effective &= set(cpu_list(status_mask))
    return {"allowed": sorted(effective), "sched_getaffinity": allowed, "proc_status_affinity": status_mask,
            "cgroup": cgroups, "cpuset_files": cpusets, "topology": topology, "lscpu_e": raw}


def snapshot():
    counters = {}
    for line in Path("/proc/stat").read_text(encoding="ascii").splitlines():
        fields = line.split()
        if not fields or not fields[0].startswith("cpu") or not fields[0][3:].isdigit():
            continue
        user, nice, system, idle, iowait, irq, softirq, steal = map(int, fields[1:9])
        counters[int(fields[0][3:])] = (user + nice + system + irq + softirq, idle + iowait, steal)
    memory = proc_status("/proc/meminfo").get("MemAvailable", "").split()
    return {"time": time.monotonic(), "cpu": counters, "memory_mib": int(memory[0]) / 1024 if memory else None,
            "cpu_pressure": read("/proc/pressure/cpu").strip(),
            "memory_pressure": read("/proc/pressure/memory").strip()}


def activity(before, after, cpus):
    result = {}
    for cpu in cpus:
        if cpu not in before["cpu"] or cpu not in after["cpu"]:
            continue
        busy, idle, steal = (b - a for a, b in zip(before["cpu"][cpu], after["cpu"][cpu]))
        total = busy + idle + steal
        if min(busy, idle, steal) >= 0 and total > 0:
            result[cpu] = {"busy": busy / total, "steal": steal / total, "busy_ticks": busy}
    return result


def observations(settings, cpus):
    before = snapshot()
    samples = []
    for _ in range(settings["samples"]):
        time.sleep(settings["interval"])
        after = snapshot()
        samples.append({**{key: value for key, value in after.items() if key != "cpu"},
                        "activity": activity(before, after, cpus)})
        before = after
    return samples


def physical_key(cpu, topology):
    entry = topology[cpu]
    if len(entry["siblings"]) > 1:
        return tuple(entry["siblings"])
    if entry["socket"] is not None and entry["core"] is not None:
        return entry["socket"], entry["core"], -1
    return (cpu,)


def choose(information, samples, settings, threads, requested=None):
    topology = information["topology"]
    allowed = information["allowed"]
    allow_busy = settings.get("allow_busy", False)
    if requested is not None and (len(requested) != threads or not set(requested) <= set(allowed)):
        raise ValueError("CPU list must match --threads and be within the online, allowed affinity mask")
    if not allow_busy and any(row["memory_mib"] is None or row["memory_mib"] < settings["min_memory_mib"]
                              for row in samples):
        return None

    def rank(cpu):
        if allow_busy:
            return 0, 0, cpu
        family = {cpu, *topology[cpu]["siblings"]}
        points = [row["activity"].get(sibling) for row in samples for sibling in family if sibling in topology]
        if not points or any(point is None or point["busy"] > settings["max_idle_busy"] or
                             point["steal"] > settings["max_steal"] for point in points):
            return None
        return max(point["busy"] for point in points), statistics.mean(point["busy"] for point in points), cpu

    ranks = [result for cpu in requested or allowed if (result := rank(cpu)) is not None]
    if requested is not None:
        return requested if len(ranks) == threads else None
    distinct, by_node = {}, defaultdict(list)
    for rank_value in sorted(ranks):
        cpu = rank_value[-1]
        key = physical_key(cpu, topology)
        if key not in distinct:
            distinct[key] = rank_value
            by_node[topology[cpu]["node"]].append(rank_value)
    local = [group[:threads] for node, group in by_node.items() if node is not None and len(group) >= threads]
    candidates = min(local, key=lambda group: (max(group), sum(row[1] for row in group))) if local else list(distinct.values())[:threads]
    selected = {row[-1] for row in candidates}
    if allow_busy and len(selected) < threads:
        remaining = [cpu for cpu in allowed if cpu not in selected]
        selected.update(remaining[:threads - len(selected)])
    return sorted(selected) if len(selected) == threads else None


def wait_for_allocation(information, settings, threads, requested=None):
    if settings.get("allow_busy", False):
        cpus = choose(information, [], settings, threads, requested)
        if cpus is None:
            raise ValueError("The allowed affinity mask has fewer CPUs than --threads")
        return cpus, []
    started = time.monotonic()
    history = []
    while True:
        samples = observations(settings, information["topology"])
        history.extend(samples)
        cpus = choose(information, samples, settings, threads, requested)
        if cpus is not None:
            return cpus, history
        if time.monotonic() - started >= settings["wait_seconds"]:
            raise RuntimeError("No low-contention CPU allocation met the configured thresholds")


def task_sample(pid):
    root = Path(f"/proc/{pid}")
    stat = read(root / "stat").rsplit(")", 1)[-1].split()
    if len(stat) < 13:
        return None
    # The process-wide counters retain CPU time from terminated contention workers.
    ticks = int(stat[11]) + int(stat[12])
    tasks = {}
    try:
        for task in (root / "task").iterdir():
            sched = read(task / "schedstat").split()
            mask = proc_status(task / "status").get("Cpus_allowed_list", "").strip()
            if len(sched) >= 2 and mask:
                tasks[task.name] = {"run_ns": int(sched[0]), "wait_ns": int(sched[1]), "affinity": mask}
    except (FileNotFoundError, ProcessLookupError):
        pass
    return {"ticks": ticks, "tasks": tasks}


def interference(before, after, cpus, own_ticks, topology, settings):
    selected = activity(before, after, cpus)
    siblings = {sibling for cpu in cpus for sibling in topology[cpu]["siblings"]} - set(cpus)
    nearby = activity(before, after, siblings)
    seconds = after["time"] - before["time"]
    capacity = seconds * os.sysconf("SC_CLK_TCK") * len(cpus)
    external = max(0.0, (sum(row["busy_ticks"] for row in selected.values()) - own_ticks) / capacity)
    steal = max((row["steal"] for row in (*selected.values(), *nearby.values())), default=0)
    sibling_busy = max((row["busy"] for row in nearby.values()), default=0)
    reasons = []
    if len(selected) != len(cpus):
        reasons.append("cpu_counters_unavailable")
    if external > settings["max_external"]:
        reasons.append("external_cpu")
    if sibling_busy > settings["max_idle_busy"]:
        reasons.append("external_smt_sibling")
    if steal > settings["max_steal"]:
        reasons.append("steal")
    if after["memory_mib"] is None or after["memory_mib"] < settings["min_memory_mib"]:
        reasons.append("available_memory")
    return {"external_busy_fraction": external, "steal_fraction": steal, "sibling_busy_fraction": sibling_busy,
            "own_ticks": own_ticks, "selected": selected, "unselected_siblings": nearby, "reasons": reasons}


def rejection_reason(samples, missing_monitor, settings):
    if any("worker_affinity" in row["reasons"] for row in samples):
        return "worker_affinity"
    if settings.get("allow_busy", False):
        return None
    if missing_monitor:
        return "monitor_unavailable"
    streak = 0
    for row in samples:
        streak = streak + 1 if row["reasons"] else 0
        if streak >= settings["bad_intervals"]:
            return "resource_interference"
    return None


def monitored_run(args, command, stdout, stderr, record):
    cpus, information, settings = args.cpus, args.cpu_information, args.cpu_settings
    allow_busy = settings.get("allow_busy", False)
    attempts = json.loads(record.read_text(encoding="utf-8"))["attempts"] if record.is_file() else []
    for attempt in range(settings["retries"] + 1):
        try:
            _, preflight = wait_for_allocation(information, settings, args.threads, cpus)
        except RuntimeError:
            attempts.append({"attempt": len(attempts) + 1, "accepted": False, "reason": "preflight_timeout"})
            atomic_json(record, {"cpus": cpus, "allow_busy": allow_busy, "attempts": attempts})
            raise
        stdout.seek(0)
        stdout.truncate()
        stderr.seek(0)
        stderr.truncate()
        before = snapshot()
        launch_time = before["time"]
        prior = {"ticks": 0, "tasks": {}}
        samples = []
        with subprocess.Popen(["taskset", "-c", ",".join(map(str, cpus)), *map(str, command)],
                              stdout=stdout, stderr=stderr) as child:
            while True:
                try:
                    child.wait(timeout=settings["interval"])
                    break
                except subprocess.TimeoutExpired:
                    pass
                current = task_sample(child.pid)
                after = snapshot()
                if current is None:
                    continue
                metrics = interference(before, after, cpus, current["ticks"] - prior["ticks"],
                                       information["topology"], settings)
                tasks = current["tasks"]
                misplaced = [tid for tid, task in tasks.items()
                             if not set(cpu_list(task["affinity"])) <= set(cpus)]
                if misplaced:
                    metrics["reasons"].append("worker_affinity")
                wait = sum(task["wait_ns"] - prior["tasks"][tid]["wait_ns"] for tid, task in tasks.items()
                           if tid in prior["tasks"] and task["wait_ns"] >= prior["tasks"][tid]["wait_ns"])
                samples.append({**{key: value for key, value in after.items() if key != "cpu"}, **metrics,
                                "interval_start": before["time"], "worker_wait_ns": wait,
                                "worker_affinity": {tid: task["affinity"] for tid, task in tasks.items()}})
                before, prior = after, current
            wall = time.monotonic() - launch_time
            missing_monitor = not samples and wall >= 2 * settings["interval"]
            reason = rejection_reason(samples, missing_monitor, settings)
            coverage = ("sampled" if samples else "unavailable" if missing_monitor else
                        "not_sampled" if allow_busy else "preflight_only")
            attempts.append({"attempt": len(attempts) + 1, "accepted": reason is None and child.returncode == 0,
                             "returncode": child.returncode, "preflight": preflight, "samples": samples,
                             "wall_seconds": wall, "rejection_reason": reason, "monitor_coverage": coverage})
            atomic_json(record, {"cpus": cpus, "allow_busy": allow_busy, "attempts": attempts})
            if child.returncode or reason is None:
                return subprocess.CompletedProcess(command, child.returncode)
        log(f"Rejected {record.stem} attempt {attempt + 1} ({reason})")
    raise RuntimeError(f"{record.stem}: repeated contamination under the frozen CPU allocation")
