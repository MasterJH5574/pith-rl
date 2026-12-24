"""End a training run when one of its Ray actors dies.

The driver mostly waits for the rollout manager. When a trainer rank dies meanwhile, nothing asks that rank for
anything until the next update, and when the engine dies the episodes keep retrying their requests: the run would hold
two nodes and do nothing. Ray records every actor's end with its reason, so a thread of the driver reads that.
"""
import json
import os
import signal
import threading
import time

EVERY = 10  # seconds
GRACE = 120  # seconds for the driver to clean up before it is ended


def deaths(actors):
    """The actors that ended without being asked to, as text, from Ray's actor table."""
    found = []
    for actor in actors.values():
        if actor['State'] != 'DEAD':
            continue
        cause = actor['DeathCause']
        kind = cause.WhichOneof('context')
        if kind == 'actor_died_error_context':
            died = cause.actor_died_error_context
            reason = type(died).DESCRIPTOR.fields_by_name['reason'].enum_type.values_by_number[died.reason].name
            # ray.kill, a dropped handle and an exit the actor asked for are how a run tidies up.
            if reason not in ('WORKER_DIED', 'NODE_DIED') or 'type: INTENDED_' in died.error_message:
                continue
            text = f'{reason}: {" ".join(died.error_message.split())[:400]}'
        elif kind == 'creation_task_failure_context':
            text = 'its constructor failed'
        else:
            continue
        found.append(f'{actor["ActorClassName"]} (pid {actor["Pid"]} on {actor["Address"]["IPAddress"]}) died. {text}')
    return found


def watch(output, stop, actors, end=os._exit, interrupt=lambda: os.kill(os.getpid(), signal.SIGINT)):
    """Until `stop` is set, look for a dead actor. On one, record the cause and interrupt the driver."""
    while not stop.wait(EVERY):
        try:
            found = deaths(actors())
        except Exception as error:
            print('Actor watch: no answer from Ray:', repr(error), flush=True)
            continue
        if not found:
            continue
        print('ENDING THE RUN: ' + ' | '.join(found), flush=True)
        (output / 'driver-result.json').write_text(json.dumps(
            {'status': 'failed', 'cause': 'a Ray actor died', 'actors': found, 'at': time.time()}, indent=2))
        interrupt()
        if not stop.wait(GRACE):
            print(f'The driver did not end within {GRACE} s; ending it', flush=True)
        end(1)
        return


def start(output):
    """Start the watch in the driver. Returns the event that ends it."""
    from ray._private.state import actors
    stop = threading.Event()
    threading.Thread(target=watch, args=(output, stop, actors), name='tirx-actor-watch', daemon=True).start()
    return stop
