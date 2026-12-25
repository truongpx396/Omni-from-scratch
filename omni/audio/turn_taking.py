# GENERATED from chapters/ch18_duplex/main.py: edit the chapter source, not this file.
"""Library code from chapters/ch18_duplex (see its README for the explanation)."""

from omni.audio.vad import frame_db

LISTENING, THINKING, SPEAKING, INTERRUPTED = "listening", "thinking", "speaking", "interrupted"


class TurnTaker:
    """Half-duplex turn-taking with barge-in; records (time, state) at every change."""

    def __init__(self):
        self.state, self.history = LISTENING, [(0.0, LISTENING)]

    def go(self, state, t):
        """Move to state at time t."""
        self.state = state
        self.history.append((round(t, 3), state))

    def on_speech_start(self, t):
        """The user starts talking: interrupt an answer, or keep listening."""
        if self.state == SPEAKING:
            self.go(INTERRUPTED, t)
        elif self.state == THINKING:
            self.go(LISTENING, t)  # the user was not done after all

    def on_speech_end(self, t):
        """The user stopped talking: time to think of an answer."""
        if self.state == LISTENING:
            self.go(THINKING, t)

    def on_reply_ready(self, t):
        """The answer is ready to play."""
        if self.state == THINKING:
            self.go(SPEAKING, t)

    def on_playback_stopped(self, t):
        """Playback finished or was cut: listen again."""
        if self.state in (SPEAKING, INTERRUPTED):
            self.go(LISTENING, t)


def simulate(user_wave, vad, think_seconds=0.3, reply_seconds=2.0, rate=16000):
    """Run turn-taking over a user recording; return the history and when playback was cut."""
    frame, machine = vad.frame_ms / 1000, TurnTaker()
    ready_at = playing_until = cut_at = None
    for i, db in enumerate(frame_db(user_wave, rate, vad.frame_ms).tolist()):
        t = (i + 1) * frame  # a frame is known once it has fully arrived
        event = vad.update(db)
        if event == "start":
            machine.on_speech_start(t)
            if machine.state == INTERRUPTED:
                cut_at = t
                machine.on_playback_stopped(t)  # stop playback in the same frame
        elif event == "end":
            machine.on_speech_end(t)
            ready_at = t + think_seconds
        if machine.state == THINKING and t >= ready_at:
            machine.on_reply_ready(t)
            playing_until = t + reply_seconds
        if machine.state == SPEAKING and t >= playing_until:
            machine.on_playback_stopped(t)
    return {"history": machine.history, "cut_at": cut_at}
