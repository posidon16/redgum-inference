"""Shared generation defaults for raw worker chat and coding assistant APIs."""
import os


EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def effort(value):
    if value in EFFORTS or (type(value) is int and 1 <= value <= 100):
        return value
    raise ValueError("Invalid reasoning effort")


def temperature(value):
    if type(value) not in (int, float) or not (value == 0 or 1e-6 <= value <= 2):
        raise ValueError("Invalid temperature")
    return value


def default_effort():
    value = os.environ.get("REDGUM_REASONING_EFFORT", "medium")
    return effort(int(value) if value.isdecimal() else value)


DEFAULT_EFFORT = default_effort()
DEFAULT_TEMPERATURE = temperature(float(os.environ.get("REDGUM_TEMPERATURE", "1.0")))


def request_options(body):
    """Treat null like omission only on optional generation controls."""
    optional = ("seed", "top_p", "n", "stream_options", "max_tokens", "max_completion_tokens")
    cleaned = {k: v for k, v in body.items() if v is not None or k not in optional}
    limits = [cleaned[k] for k in ("max_tokens", "max_completion_tokens") if k in cleaned]
    if any(type(x) is not int or x <= 0 for x in limits) or len(set(limits)) > 1:
        raise ValueError("Expected one positive output limit")
    if "n" in cleaned and (type(cleaned["n"]) is not int or cleaned["n"] != 1):
        raise ValueError("Only one completion per request is supported")
    options = cleaned.get("stream_options", {})
    if not isinstance(options, dict) or type(options.get("include_usage", False)) is not bool:
        raise ValueError("Invalid stream options")
    return cleaned


def request_temperature(body):
    value = body.get("temperature")
    return DEFAULT_TEMPERATURE if value is None else temperature(value)


def template_options(body):
    opts = body.get("chat_template_kwargs", {})
    if not isinstance(opts, dict):
        raise ValueError("Invalid template options")
    for flag in ("thinking", "enable_thinking", "drop_thinking"):
        if flag in opts and type(opts[flag]) is not bool:
            raise ValueError("Expected boolean template flag")
    enabled = opts.get("thinking", opts.get("enable_thinking"))
    if "thinking_mode" in opts:
        if opts["thinking_mode"] not in ("thinking", "chat"):
            raise ValueError("Invalid thinking mode")
        enabled = opts["thinking_mode"] == "thinking"
    value = body.get("reasoning_effort")
    if value is None:
        value = opts.get("reasoning_effort")
    if value is None:
        value = "medium" if enabled and DEFAULT_EFFORT == "none" else DEFAULT_EFFORT
    value = effort(value)
    return dict(enable_thinking=enabled is not False and value != "none",
                reasoning_effort=value, drop_thinking=opts.get("drop_thinking", True))
