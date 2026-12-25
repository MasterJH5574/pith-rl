"""resend(ask): await ask(), again after a pause while the judge is busy or its connection dropped: no verdict or time was
seen then, so the same request is safe to repeat (kcoral_evaluator.judge_retry). Up to HOURS of waiting."""
import asyncio, time
HOURS = 2


async def resend(ask):
    from examples.tirx_agent.kcoral_evaluator import EvaluationInfrastructureError, judge_retry, retry_pause
    begun, times = time.monotonic(), 0
    while True:
        try:
            return await ask()
        except EvaluationInfrastructureError as error:
            if not judge_retry(error, time.monotonic() - begun < HOURS * 3600):
                raise
            times += 1
            print(f'no answer ({error}); sent again, time {times}', flush=True)
            await asyncio.sleep(retry_pause(error, times))
