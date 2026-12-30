"""Read-only snapshot of memory use by running processes and Windows services."""
import psutil

MIB = 1024 ** 2
GIB = 1024 ** 3
HIGH_MEMORY_MIN_BYTES = 512 * MIB
HIGH_MEMORY_RATIO = 0.05
MAX_REPORTED_PROCESSES = 10


def _service_names_by_pid():
    """Return service display names keyed by process ID when Windows exposes them."""
    services_by_pid = {}
    service_iterator = getattr(psutil, 'win_service_iter', None)
    if service_iterator is None:
        return services_by_pid
    try:
        for service in service_iterator():
            try:
                info = service.as_dict()
                pid = info.get('pid')
                if pid:
                    label = info.get('display_name') or info.get('name') or 'Windows service'
                    services_by_pid.setdefault(pid, set()).add(label)
            except (psutil.Error, OSError):
                continue
    except (psutil.Error, OSError):
        pass
    return services_by_pid


def get_memory_report():
    """Summarize current system memory and the largest process consumers."""
    try:
        memory = psutil.virtual_memory()
        processes = []
        for process in psutil.process_iter(['pid', 'name', 'memory_info']):
            try:
                info = process.info
                memory_info = info.get('memory_info')
                if memory_info is None:
                    continue
                processes.append({
                    'pid': info.get('pid'),
                    'name': info.get('name') or 'Unknown process',
                    'rss': memory_info.rss,
                })
            except (psutil.Error, OSError):
                continue
        processes.sort(key=lambda item: item['rss'], reverse=True)
    except (psutil.Error, OSError) as error:
        return f'I could not read current memory usage: {error}'

    threshold = max(HIGH_MEMORY_MIN_BYTES, int(memory.total * HIGH_MEMORY_RATIO))
    high_usage = [item for item in processes if item['rss'] >= threshold]
    services_by_pid = _service_names_by_pid()
    lines = [
        f'Memory in use: {memory.percent:.1f}% '
        f'({memory.used / GIB:.1f} of {memory.total / GIB:.1f} GiB).',
        f'High-usage threshold: {threshold / MIB:.0f} MiB '
        f'(the larger of 512 MiB or 5% of installed RAM).',
    ]

    if high_usage:
        shown = high_usage[:MAX_REPORTED_PROCESSES]
        lines.append(f'Processes above threshold ({len(high_usage)} found):')
    else:
        shown = processes[:5]
        lines.append('No process is above the high-usage threshold. Largest processes:')

    for item in shown:
        usage = f"{item['rss'] / MIB:.0f} MiB ({item['rss'] / memory.total * 100:.1f}%)"
        service_names = sorted(services_by_pid.get(item['pid'], ()))
        service_note = f"; services: {', '.join(service_names[:4])}" if service_names else ''
        lines.append(f"- {item['name']} (PID {item['pid']}): {usage}{service_note}")

    omitted = len(high_usage) - len(shown) if high_usage else 0
    if omitted > 0:
        lines.append(f'...and {omitted} more process(es) above the threshold.')
    return '\n'.join(lines)
