"""Emit two-worker histories for the Julia pool. Each acquire has an expected lease ID."""

from hypothesis import assume, given, settings, strategies as st


def history(actions):
    held, pool, events = {}, {"A": [], "B": []}, []
    serial = 0
    for worker, action in actions:
        if action == "reset":
            for bucket in pool.values():
                bucket.clear()
            events.append("reset")
        elif action in pool and worker not in held:
            if pool[action]:
                lease = pool[action].pop()
            else:
                serial += 1
                lease = serial
            held[worker] = (action, lease)
            events.append(f"{worker},{action},{lease}")
        elif action not in pool and worker in held:
            key, lease = held.pop(worker)
            if action == "ok":
                pool[key].append(lease)
            events.append(f"{worker},{action},{lease}")
    return " ".join(events)


@settings(max_examples=200, database=None, derandomize=True, deadline=None)
@given(st.lists(st.tuples(st.integers(1, 2),
                          st.sampled_from(["A", "B", "ok", "fail", "oversize", "reset"])),
                min_size=6, max_size=50))
def emit(actions):
    events = history(actions)
    assume(bool(events))
    print(events)


if __name__ == "__main__":
    print(history([(1, "A"), (2, "A"), (2, "ok"), (1, "ok"), (1, "A"), (2, "A"),
                   (2, "fail"), (1, "oversize"), (2, "A"), (2, "ok"), (1, "B"),
                   (1, "ok"), (1, "A"), (2, "B"), (1, "reset"), (2, "ok"), (1, "B")]))
    emit()
