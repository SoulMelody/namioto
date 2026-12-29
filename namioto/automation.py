# SPDX-License-Identifier: AGPL-3.0-only
"""One MIDI controller or pitch wheel on one channel, over an immutable event snapshot."""

from __future__ import annotations

from bisect import bisect_left, bisect_right

from namioto.project import NOTE_DECIMALS, MidiEvent


class ControllerLane:
    """Index events by time for drawing, keeping the original tuple in source order.

    Multiple messages at the same time are legal (e.g. RPN). A direct hit edits only that
    message. Writing by time updates the last one at that time, the effective value.
    """

    def __init__(self, events: tuple[MidiEvent, ...], channel: int, control: int | None):
        self.events = events
        self.channel = channel
        self.control = control
        self.kind = "pitchwheel" if control is None else "control_change"
        self.indices = sorted(
            (
                i
                for i, event in enumerate(events)
                if event.channel == channel
                and event.type == self.kind
                and (control is None or event.control == control)
            ),
            key=lambda i: events[i].time,
        )
        self._by_time = {round(events[i].time, NOTE_DECIMALS): i for i in self.indices}
        self._times = [events[i].time for i in self.indices]

    def between(self, start: float, end: float, *, include_previous: bool = False) -> list[int]:
        """Visible indices, optionally with the value held across the left edge."""
        first = bisect_left(self._times, start)
        if include_previous and first:
            first -= 1
        return self.indices[first : bisect_right(self._times, end)]

    def at(self, seconds: float) -> int | None:
        return self._by_time.get(round(seconds, NOTE_DECIMALS))

    def _clamp(self, value: int) -> int:
        if self.control is None:
            return min(8191, max(-8192, int(value)))
        return min(127, max(0, int(value)))

    def draw(self, points: dict[float, int]) -> tuple[MidiEvent, ...]:
        """Write a stroke in seconds. Let the exporter route new events to the channel's track."""
        events = list(self.events)
        written = {}
        for seconds, value in points.items():
            seconds = max(0.0, seconds)
            key = round(seconds, NOTE_DECIMALS)
            index = written.get(key, self._by_time.get(key))
            if index is None:
                written[key] = len(events)
                events.append(MidiEvent(seconds, self.kind, self.channel, self._clamp(value), self.control or 0))
            else:
                events[index] = events[index]._replace(value=self._clamp(value))
        return tuple(events)

    def move(self, index: int, seconds: float, value: int) -> tuple[MidiEvent, ...]:
        """A vertical edit keeps sub-grid timing, track and sequence. Never erase a neighbour."""
        events = list(self.events)
        current = events[index]
        seconds = max(0.0, seconds)
        if self.at(seconds) is None:
            current = current._replace(time=seconds, seq=-1)
        events[index] = current._replace(value=self._clamp(value))
        return tuple(events)

    def delete(self, index: int) -> tuple[MidiEvent, ...]:
        return self.events[:index] + self.events[index + 1 :]
