"""Render paired throughput and latency columns directly from the report medians."""
from html import escape
from math import ceil, floor, log10

from .workloads import TOTALS


THROUGHPUT = "output_tokens_per_s"
CHART_LANGUAGES = ("zh-CN", "en")
STATS = ("mean", "p50", "p95", "p99")
LABELS = {
    "e2e": ("端到端延迟", "End-to-end latency", "E2E"),
    "tpot": ("每 token 耗时", "Time per output token", "TPOT"),
    "ttft": ("首 token 延迟", "Time to first token", "TTFT"),
    "itl": ("相邻 token 间隔", "Inter-token latency", "ITL"),
    "max_itl": ("最长停顿", "Longest pause", "Max ITL"),
}
OFFLINE = {
    "zh-CN": {"D1": "均匀随机长度请求", "D2": "长短混合请求"},
    "en": {"D1": "Uniform random lengths", "D2": "Mixed prompt lengths"},
}
ENGINES = {"A": ("nano-vllm", "#3566BF"), "B": ("nano-vllm-v1", "#D06022")}
INK, MUTED = "#172C46", "#485F77"


def _metrics(case):
    return ("e2e", "tpot", "ttft", "itl") + (("max_itl",) if case == "S2" else ())


def latency_key(case, metric, stat):
    prefix = "wave1_" if case == "S2" else ""
    field = "latency" if metric == "e2e" else metric
    return f"{prefix}{field}_{stat}_ms"


def latency_fields(case):
    return tuple(latency_key(case, metric, stat) for metric in _metrics(case) for stat in STATS)


def grouped_charts(report, *, chart_language="zh-CN"):
    if chart_language not in CHART_LANGUAGES:
        raise ValueError(f"Unsupported chart language: {chart_language}")
    english = chart_language == "en"
    suffix = "-en.svg" if english else ".svg"
    cases, charts = report["cases"], {}
    if "D1" in cases:
        names = OFFLINE[chart_language]
        groups = [(name, f"{case}.throughput", cases[case][THROUGHPUT]) for case, name in names.items()]
        charts["offline-throughput" + suffix] = _columns(
            report, names, groups, "Offline throughput" if english else "离线输出吞吐量",
            "All requests submitted at once" if english else "离线批处理 · 全部请求一次性提交",
            "Output tokens/s" if english else "输出吞吐量 (token/s)", english=english, offline=True,
        )
    stats = ("Mean" if english else "平均", "P50", "P95", "P99")
    for case in ("S1", "S2", "S3"):
        if case not in cases:
            continue
        if case == "S2":
            subtitle = ("First 16 requests · 8 long prompts at 500 ms" if english else
                        "双波突发 · 首批 16 条，500 ms 后追加 8 条")
        else:
            count = TOTALS[case][0]
            arrival = f"Poisson arrivals · {count:,} requests" if english else f"泊松到达 · {count:,} 条请求"
            subtitle = f'{arrival} · {report["request_rate"]:.4g} req/s'
        for metric in _metrics(case):
            zh_title, en_title, axis = LABELS[metric]
            title = en_title if english else zh_title
            if case == "S2" and not english:
                title = "已有请求 · " + title
                if metric == "max_itl":
                    axis = "最大 ITL"
            groups = [(label, f"{case}.{metric}.{stat}", cases[case][latency_key(case, metric, stat)])
                      for stat, label in zip(STATS, stats, strict=True)]
            filename = f"{case.lower()}-{metric.replace('_', '-')}{suffix}"
            charts[filename] = _columns(report, (case,), groups, title, subtitle, f"{axis} (ms)", english=english)
    return charts


def _scale(peak):
    # Leave space above the tallest column for its label.
    target = peak * 1.15 / 5
    base = 10 ** floor(log10(target))
    step = next(n * base for n in (1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if n * base >= target)
    return step, ceil(peak * 1.15 / step)


def _columns(report, cases, groups, title, subtitle, axis, *, english, offline=False):
    compiled = sum(t["case"] in cases for t in report["compilations"])
    if english:
        title += " (higher is better)" if offline else " (lower is better)"
        description = f"{axis}. Each pair shows nano-vllm on the left and nano-vllm-v1 on the right."
        title_size = 36
    else:
        title += "（越高越好）" if offline else "（越低越好）"
        description = f"{axis}。每组左侧为 nano-vllm，右侧为 nano-vllm-v1。"
        title_size = 38 if "S2" in cases else 44
    gpu = escape(report["gpu_name"])
    extra = 44 if compiled else 0
    left, right, top, zero = 170, 1180, 174 + extra, 608 + extra
    height = zero + 82
    peak = max(data[e]["median"] for _, _, data in groups for e in ENGINES)
    step, ticks = _scale(peak)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 {height}" width="1200" height="{height}"'
        ' role="img" font-family="Arial, Noto Sans CJK SC, Microsoft YaHei, sans-serif">',
        f'<title>{title} · {subtitle} · {gpu}</title>',
        f'<desc>{description}</desc>',
        f'<rect width="1200" height="{height}" fill="white"/>',
    ]

    def label(x, y, value, size, color=INK, weight=700, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}" text-anchor="{anchor}">{value}</text>')

    label(30, 59, title, title_size)
    label(30, 112, subtitle, 31, MUTED, 500)
    for x, (name, color) in zip((716, 932), ENGINES.values()):
        svg.append(f'<rect x="{x}" y="33" width="28" height="28" rx="4" fill="{color}"/>')
        label(x + 39, 59, name, 32)
    label(1170, 112, f"{gpu} · eager", 31, MUTED, 500, "end")
    if compiled:
        total = 2 * report["paired_runs"] * len(cases)
        warning = (f"Compilation occurred during {compiled} of {total} timed runs" if english else
                   f"计时期间有 {compiled} / {total} 次测量发生编译")
        label(30, 156, warning, 28, "#9F4217")

    svg.append(f'<g transform="translate(44 {(top + zero) / 2}) rotate(-90)">')
    label(0, 0, axis, 33, anchor="middle")
    svg.append("</g>")
    for i in range(ticks, -1, -1):
        y = zero - (zero - top) * i / ticks
        color = "#DBE4EE" if i else "#7890A8"
        svg.append(f'<path d="M{left} {y}H{right}" stroke="{color}" stroke-width="2"/>')
        number = f"{i * step:,.6f}".rstrip("0").rstrip(".")
        label(left - 14, y + 10, number, 29, MUTED, 500, "end")

    span = (right - left) / len(groups)
    width = 145 if offline else 98
    # Allow for two five-digit labels in a single group at small display sizes.
    size = 34
    if not offline and peak >= 1_000:
        size = 30 if peak >= 10_000 else 32
    for index, (name, key, data) in enumerate(groups):
        center = left + span * (index + 0.5)
        label(center, zero + 55, name, 36, anchor="middle")
        for side, (engine, (_, color)) in zip((-1, 1), ENGINES.items()):
            value = data[engine]["median"]
            h = (zero - top) * value / (ticks * step)
            x = center + side * (width + 16) / 2
            svg.append(f'<rect x="{x - width / 2}" y="{zero - h:.4f}" width="{width}" height="{h:.4f}"'
                       f' fill="{color}" data-key="{key}.{engine}" data-value="{value}"/>')
            number = f"{value:,.2f}" if value < 100 else f"{value:,.1f}"
            # Offset the labels slightly toward the outer edges of a pair.
            tx = x + side * 6
            svg.append(f'<rect x="{tx - 62}" y="{zero - h - 45:.4f}" width="124" height="39" fill="white"/>')
            label(tx, round(zero - h - 13, 2), number, size, anchor="middle")
    return "\n".join([*svg, "</svg>", ""])
