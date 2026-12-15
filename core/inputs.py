import math

STICK_DEADZONE = .20
STICK_DIAGONAL_RATIO = .90


def stick_command(hand):
    """Return the selected jog axis and signed rate fraction. Ignore diagonals."""
    axes = hand["axes"]
    if hand.get("mapping") != "xr-standard" or len(axes) < 4 or not all(-1 <= a <= 1 for a in axes[2:4]):
        return None, 0.
    x, y = axes[2:4]
    largest = max(abs(x), abs(y))
    if largest <= STICK_DEADZONE:
        return "center", 0.
    if min(abs(x), abs(y)) >= STICK_DIAGONAL_RATIO * largest:
        return "diagonal", 0.
    axis, value = ("base", x) if abs(x) > abs(y) else ("lift", y)
    return axis, -math.copysign((largest - STICK_DEADZONE) / (1. - STICK_DEADZONE), value)


def base_buttons_free(hand):
    buttons = hand["buttons"]
    return (not buttons[0]["pressed"] and buttons[0]["value"] <= .3
            and not any(buttons[i]["pressed"] for i in (1, 4, 5)))


def trigger_active(button, *, following):
    return button["pressed"] and (button["value"] > .3 if following else button["value"] >= .6)


def trigger_release_reason(button):
    return f"右扳机结束跟踪（pressed={button['pressed']}，value={button['value']:.2f}）"


class DelayTracker:
    """Relative transport delay above the fastest arrival in this XR session."""
    def __init__(self):
        self.minimum = None
        self.previous = None
        self.jitter_ms = None

    def observe(self, capture_ms, arrival):
        offset = arrival - capture_ms / 1000.
        if self.minimum is None:
            self.minimum = offset
        self.minimum = min(self.minimum, offset)
        if self.previous is not None:
            self.jitter_ms = abs(offset - self.previous) * 1000.
        self.previous = offset
        return offset - self.minimum
