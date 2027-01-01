"""Apply the extended abandoned-run stop to the crewAI PR branch."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(".")
SRC = ROOT / "lib/crewai/src/crewai"

RUN_GUARD = '''"""Cooperative stop signal for runs whose caller has already given up.

A worker thread or background task cannot be killed from outside. When its
caller stops waiting (a task timeout or a cancelled async kickoff), the caller
marks the run as abandoned here. Work that belongs to the run checks the mark
just before it would start a model request or a tool call, and stops instead.
A call already in progress is allowed to finish.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar


class RunAbandonedError(TimeoutError):
    """Raised inside a run that its caller has stopped waiting for."""

    def __init__(self, next_step: str) -> None:
        super().__init__(f"Caller stopped waiting for this run before {next_step}")
        # The flow runtime already got the caller's own TimeoutError/CancelledError;
        # it must not record this as a second failure.
        self._flow_listener_logged = True  # type: ignore[attr-defined]


class _RunScope:
    """Caller-facing state for one guarded block. Child scopes inherit it."""

    __slots__ = ("_parent", "_abandoned")

    def __init__(self, parent: _RunScope | None) -> None:
        self._parent = parent
        self._abandoned = False

    def abandon(self) -> None:
        self._abandoned = True

    def abandoned(self) -> bool:
        return self._abandoned or (
            self._parent is not None and self._parent.abandoned()
        )


_active_scope: ContextVar[_RunScope | None] = ContextVar(
    "crewai_active_run_scope", default=None
)


@contextmanager
def run_scope(
    stop_on: tuple[type[BaseException], ...],
) -> Generator[_RunScope, None, None]:
    """Track a run and abandon it when this block ends with one of ``stop_on``.

    Context is copied for threads and asyncio tasks started inside the block,
    so they see the same scope object and stop once it is abandoned.
    """
    scope = _RunScope(parent=_active_scope.get())
    token = _active_scope.set(scope)
    try:
        yield scope
    except stop_on:
        scope.abandon()
        raise
    finally:
        _active_scope.reset(token)


def check_run_active(next_step: str) -> None:
    """Raise RunAbandonedError if the current run's caller stopped waiting."""
    scope = _active_scope.get()
    if scope is not None and scope.abandoned():
        raise RunAbandonedError(next_step)
'''


def _replace(path: Path, old: str, new: str, count: int = 1) -> None:
    text = path.read_text()
    found = text.count(old)
    assert found == count, (
        f"{path}: expected {count} match(es), found {found} for:\n{old[:240]}"
    )
    path.write_text(text.replace(old, new))


def _section(path: Path, start: str, end: str, new: str) -> None:
    text = path.read_text()
    assert text.count(start) == 1, f"{path}: start not unique: {start[:120]}"
    i = text.index(start)
    j = text.index(end, i)
    path.write_text(text[:i] + new + text[j:])


def patch_agent_core() -> None:
    p = SRC / "agent/core.py"
    _replace(
        p,
        "from crewai.utilities.pydantic_schema_utils import generate_model_description\n"
        "from crewai.utilities.string_utils import sanitize_tool_name\n",
        "from crewai.utilities.pydantic_schema_utils import generate_model_description\n"
        "from crewai.utilities.run_guard import RunAbandonedError, run_scope\n"
        "from crewai.utilities.string_utils import sanitize_tool_name\n",
    )
    _replace(
        p,
        "_passthrough_exceptions: tuple[type[Exception], ...] = (\n"
        "    ToolExecutionFailedError,\n"
        "    HookAborted,\n"
        ")\n",
        "_passthrough_exceptions: tuple[type[Exception], ...] = (\n"
        "    ToolExecutionFailedError,\n"
        "    HookAborted,\n"
        "    RunAbandonedError,\n"
        ")\n",
    )

    _section(
        p,
        "    def _execute_with_timeout(self, task_prompt: str, task: Task, timeout: int) -> Any:\n",
        "    def _execute_without_timeout(self, task_prompt: str, task: Task) -> Any:\n",
        '''    def _execute_with_timeout(self, task_prompt: str, task: Task, timeout: int) -> Any:
        """Execute a task with a timeout.

        Args:
            task_prompt: The prompt to send to the agent.
            task: The task being executed.
            timeout: Maximum execution time in seconds.

        Returns:
            The output of the agent.

        Raises:
            TimeoutError: If execution exceeds the timeout.
            RuntimeError: If execution fails for other reasons.
        """
        with run_scope((TimeoutError,)):
            ctx = contextvars.copy_context()
            executor = concurrent.futures.ThreadPoolExecutor()
            try:
                future = executor.submit(
                    ctx.run,
                    self._execute_without_timeout,
                    task_prompt=task_prompt,
                    task=task,
                )

                done, _ = concurrent.futures.wait([future], timeout=timeout)
                if not done:
                    if not future.cancel():
                        # The worker runs on, so the agent stays taken until it is done.
                        self._current_run = future
                        future.add_done_callback(self._end_run)
                    raise TimeoutError(
                        f"Task '{task.description}' execution timed out after {timeout} seconds. Consider increasing max_execution_time or optimizing the task."
                    )
                try:
                    return future.result()
                except _passthrough_exceptions:
                    # Wrapping a deliberate stop in RuntimeError would hide it from
                    # _check_execution_error and trigger the retry loop instead.
                    future.cancel()
                    raise
                except TimeoutError as e:
                    if not self._task_deadline_expired():
                        # Raised inside the task by user code (a tool or an LLM client
                        # timing out on its own) before the task's deadline: keep the
                        # original error and let the normal retry handling see it.
                        future.cancel()
                        raise RuntimeError(f"Task execution failed: {e!s}") from e
                    raise TimeoutError(
                        f"Task '{task.description}' execution timed out after {timeout} seconds. Consider increasing max_execution_time or optimizing the task."
                    ) from e
                except Exception as e:
                    future.cancel()
                    raise RuntimeError(f"Task execution failed: {e!s}") from e
            finally:
                # A context manager would call shutdown(wait=True), which blocks
                # until a timed-out worker returns and makes max_execution_time
                # report the timeout only after the work has already finished.
                executor.shutdown(wait=False, cancel_futures=True)

''',
    )

    _section(
        p,
        "    async def _aexecute_with_timeout(\n",
        "    async def _aexecute_without_timeout(self, task_prompt: str, task: Task) -> Any:\n",
        '''    async def _aexecute_with_timeout(
        self, task_prompt: str, task: Task, timeout: int
    ) -> Any:
        """Execute a task with a timeout asynchronously.

        Args:
            task_prompt: The prompt to send to the agent.
            task: The task being executed.
            timeout: Maximum execution time in seconds.

        Returns:
            The output of the agent.

        Raises:
            TimeoutError: If execution exceeds the timeout.
            RuntimeError: If execution fails for other reasons.
        """
        started_at = time.monotonic()
        with run_scope((TimeoutError, asyncio.CancelledError)):
            try:
                return await asyncio.wait_for(
                    self._aexecute_without_timeout(task_prompt, task),
                    timeout=timeout,
                )
            except RunAbandonedError:
                raise
            except (asyncio.TimeoutError, TimeoutError) as e:
                if (
                    not self._task_deadline_expired()
                    and time.monotonic() - started_at < timeout
                ):
                    # Raised inside the task by user code (a tool or an LLM client
                    # timing out on its own) before the task's deadline: keep the
                    # original error and let the normal retry handling see it.
                    raise RuntimeError(f"Task execution failed: {e!s}") from e
                raise TimeoutError(
                    f"Task '{task.description}' execution timed out after {timeout} seconds. "
                    "Consider increasing max_execution_time or optimizing the task."
                ) from e

''',
    )

    _replace(
        p,
        "        with tool_failure_collector() as kickoff_failures:\n"
        "            try:\n"
        "                result = await asyncio.wait_for(\n"
        "                    executor.invoke_async(inputs), timeout=executor.time_left()\n"
        "                )\n"
        "            except (asyncio.TimeoutError, TimeoutError) as e:\n"
        "                raise self._kickoff_timeout_error() from e\n",
        "        with tool_failure_collector() as kickoff_failures:\n"
        "            with run_scope((TimeoutError, asyncio.CancelledError)):\n"
        "                try:\n"
        "                    result = await asyncio.wait_for(\n"
        "                        executor.invoke_async(inputs), timeout=executor.time_left()\n"
        "                    )\n"
        "                except RunAbandonedError:\n"
        "                    raise\n"
        "                except (asyncio.TimeoutError, TimeoutError) as e:\n"
        "                    raise self._kickoff_timeout_error() from e\n",
    )

    _section(
        p,
        "    def _invoke_within_time_limit(\n",
        "    async def _abuild_knowledge(self) -> None:\n",
        '''    def _invoke_within_time_limit(
        self, executor: AgentExecutor, inputs: dict[str, str]
    ) -> dict[str, Any]:
        """Invoke ``executor``, raising TimeoutError once the kickoff's time is up.

        The limit covers the whole kickoff: a guardrail retry gets what is left
        of it, not a fresh one.
        """
        time_left = executor.time_left()
        if time_left is None:
            return cast(dict[str, Any], executor.invoke(inputs))
        if time_left <= 0:
            raise self._kickoff_timeout_error()
        with run_scope((TimeoutError, asyncio.CancelledError)):
            ctx = contextvars.copy_context()
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            try:
                future = pool.submit(ctx.run, executor.invoke, inputs)
                try:
                    return cast(dict[str, Any], future.result(timeout=time_left))
                except (concurrent.futures.TimeoutError, TimeoutError) as e:
                    # The worker cannot be stopped from here: the executor ends the
                    # run itself before its next step.
                    future.cancel()
                    raise self._kickoff_timeout_error() from e
            finally:
                # shutdown(wait=True) would block until the timed-out run returns.
                pool.shutdown(wait=False, cancel_futures=True)

''',
    )


def patch_crew() -> None:
    p = SRC / "crew.py"
    _replace(
        p,
        "from crewai.utilities.rpm_controller import RPMController\n"
        "from crewai.utilities.streaming import (\n",
        "from crewai.utilities.rpm_controller import RPMController\n"
        "from crewai.utilities.run_guard import run_scope\n"
        "from crewai.utilities.streaming import (\n",
    )
    _replace(
        p,
        "                try:\n"
        "                    self.stream = False\n"
        "                    result = await asyncio.to_thread(self.kickoff, inputs, input_files)\n"
        "                    if isinstance(result, CrewOutput):\n",
        "                try:\n"
        "                    self.stream = False\n"
        "                    result = await self._kickoff_off_loop(inputs, input_files)\n"
        "                    if isinstance(result, CrewOutput):\n",
    )
    _replace(
        p,
        "        return await asyncio.to_thread(self.kickoff, inputs, input_files)\n"
        "\n"
        "    async def kickoff_for_each_async(\n",
        "        return await self._kickoff_off_loop(inputs, input_files)\n"
        "\n"
        "    async def _kickoff_off_loop(\n"
        "        self,\n"
        "        inputs: dict[str, Any] | None,\n"
        "        input_files: dict[str, FileInput] | None,\n"
        "    ) -> CrewOutput | CrewStreamingOutput:\n"
        '        """Run kickoff in a worker thread, abandoned when the caller is cancelled."""\n'
        "        with run_scope((asyncio.CancelledError,)):\n"
        "            return await asyncio.to_thread(self.kickoff, inputs, input_files)\n"
        "\n"
        "    async def kickoff_for_each_async(\n",
    )


def patch_agent_executor() -> None:
    p = SRC / "agents/agent_executor.py"
    _replace(
        p,
        "from crewai.utilities.prompts import StandardPromptResult, SystemPromptResult\n"
        "from crewai.utilities.step_execution_context import StepExecutionContext, StepResult\n",
        "from crewai.utilities.prompts import StandardPromptResult, SystemPromptResult\n"
        "from crewai.utilities.run_guard import (\n"
        "    RunAbandonedError,\n"
        "    check_run_active,\n"
        "    run_scope,\n"
        ")\n"
        "from crewai.utilities.step_execution_context import StepExecutionContext, StepResult\n",
    )
    _replace(
        p,
        "        except HookAborted:\n"
        "            raise\n"
        "        except Exception as e:\n"
        "            if hasattr(self.agent, \"_logger\"):\n"
        "                self.agent._logger.log(\"error\", f\"Error during planning: {e!s}\")\n",
        "        except (HookAborted, RunAbandonedError):\n"
        "            raise\n"
        "        except Exception as e:\n"
        "            if hasattr(self.agent, \"_logger\"):\n"
        "                self.agent._logger.log(\"error\", f\"Error during planning: {e!s}\")\n",
    )
    _replace(
        p,
        "        try:\n"
        "            output = self._planning_handler().handle_agent_reasoning()\n",
        "        check_run_active(\"planning\")\n"
        "        try:\n"
        "            output = self._planning_handler().handle_agent_reasoning()\n",
    )
    _replace(
        p,
        "        # Build context from previous execution attempts\n"
        "        previous_context = self._build_replan_context()\n",
        "        check_run_active(\"replan\")\n"
        "        # Build context from previous execution attempts\n"
        "        previous_context = self._build_replan_context()\n",
    )
    _replace(
        p,
        "        except HookAborted:\n"
        "            raise\n"
        "        except Exception as e:\n"
        "            if hasattr(self.agent, \"_logger\"):\n"
        "                self.agent._logger.log(\"error\", f\"Error during replanning: {e!s}\")\n",
        "        except (HookAborted, RunAbandonedError):\n"
        "            raise\n"
        "        except Exception as e:\n"
        "            if hasattr(self.agent, \"_logger\"):\n"
        "                self.agent._logger.log(\"error\", f\"Error during replanning: {e!s}\")\n",
    )
    _replace(
        p,
        "        if self.state.is_finished:\n"
        "            return \"parsed\"\n"
        "\n"
        "        try:\n"
        "            enforce_rpm_limit(self.request_within_rpm_limit)\n",
        "        if self.state.is_finished:\n"
        "            return \"parsed\"\n"
        "\n"
        "        check_run_active(\"model call\")\n"
        "        try:\n"
        "            enforce_rpm_limit(self.request_within_rpm_limit)\n",
    )
    _replace(
        p,
        "            self.state.pending_tool_calls.clear()\n"
        "\n"
        "            enforce_rpm_limit(self.request_within_rpm_limit)\n",
        "            self.state.pending_tool_calls.clear()\n"
        "\n"
        "            check_run_active(\"model call\")\n"
        "            enforce_rpm_limit(self.request_within_rpm_limit)\n",
    )
    _replace(
        p,
        "        enforce_rpm_limit(self.request_within_rpm_limit)\n"
        "        try:\n"
        "            structured = get_llm_response(\n",
        "        check_run_active(\"structured final answer request\")\n"
        "        enforce_rpm_limit(self.request_within_rpm_limit)\n"
        "        try:\n"
        "            structured = get_llm_response(\n",
    )
    _replace(
        p,
        "        if self.state.is_finished:\n"
        "            return \"agent_finished\"\n"
        "\n"
        "        formatted_answer = handle_max_iterations_exceeded(\n",
        "        if self.state.is_finished:\n"
        "            return \"agent_finished\"\n"
        "\n"
        "        check_run_active(\"final answer request\")\n"
        "        formatted_answer = handle_max_iterations_exceeded(\n",
    )
    _replace(
        p,
        "        action = cast(AgentAction, self.state.current_answer)\n"
        "\n"
        "        fingerprint_context = {}\n",
        "        action = cast(AgentAction, self.state.current_answer)\n"
        "        check_run_active(\"tool call\")\n"
        "\n"
        "        fingerprint_context = {}\n",
    )
    _replace(
        p,
        "        if not self.state.pending_tool_calls:\n"
        "            return \"native_tool_completed\"\n"
        "\n"
        "        pending_tool_calls = list(self.state.pending_tool_calls)\n",
        "        if not self.state.pending_tool_calls:\n"
        "            return \"native_tool_completed\"\n"
        "\n"
        "        check_run_active(\"tool call\")\n"
        "        pending_tool_calls = list(self.state.pending_tool_calls)\n",
    )
    _replace(
        p,
        "            for tool_call in runnable_tool_calls:\n"
        "                execution_result = self._execute_single_native_tool_call(tool_call)\n",
        "            for tool_call in runnable_tool_calls:\n"
        "                check_run_active(\"tool call\")\n"
        "                execution_result = self._execute_single_native_tool_call(tool_call)\n",
    )
    _replace(
        p,
        "                    except (HookAborted, ToolExecutionFailedError):\n",
        "                    except (\n"
        "                        HookAborted,\n"
        "                        ToolExecutionFailedError,\n"
        "                        RunAbandonedError,\n"
        "                    ):\n",
    )
    _replace(
        p,
        "    def _execute_single_native_tool_call(self, tool_call: Any) -> dict[str, Any]:\n"
        "        \"\"\"Execute a single native tool call and return metadata/result.\"\"\"\n"
        "        info = extract_tool_call_info(tool_call)\n",
        "    def _execute_single_native_tool_call(self, tool_call: Any) -> dict[str, Any]:\n"
        "        \"\"\"Execute a single native tool call and return metadata/result.\"\"\"\n"
        "        check_run_active(\"tool call\")\n"
        "        info = extract_tool_call_info(tool_call)\n",
    )
    _replace(
        p,
        "        try:\n"
        "            synthesis = self.llm.call(\n",
        "        check_run_active(\"synthesis model call\")\n"
        "        try:\n"
        "            synthesis = self.llm.call(\n",
    )
    _replace(
        p,
        "            with _llm_stop_words_applied(self.llm, self):\n"
        "                await self.kickoff_async()\n"
        "\n"
        "                formatted_answer = self.state.current_answer\n",
        "            with _llm_stop_words_applied(self.llm, self):\n"
        "                with run_scope((asyncio.CancelledError,)):\n"
        "                    await self.kickoff_async()\n"
        "\n"
        "                formatted_answer = self.state.current_answer\n",
    )
    _replace(
        p,
        "        time_left = self.time_left()\n"
        "        if time_left is not None and time_left <= 0:\n",
        "        check_run_active(f\"flow step '{method_name}'\")\n"
        "        time_left = self.time_left()\n"
        "        if time_left is not None and time_left <= 0:\n",
    )


def patch_step_executor() -> None:
    p = SRC / "agents/step_executor.py"
    _replace(
        p,
        "from crewai.utilities.planning_types import TodoItem\n"
        "from crewai.utilities.step_execution_context import StepExecutionContext, StepResult\n",
        "from crewai.utilities.planning_types import TodoItem\n"
        "from crewai.utilities.run_guard import RunAbandonedError, check_run_active\n"
        "from crewai.utilities.step_execution_context import StepExecutionContext, StepResult\n",
    )
    _replace(
        p,
        "        except (ToolExecutionFailedError, HookAborted):\n"
        "            # A deliberate stop: StepResult(success=False) would let the plan\n"
        "            # carry on.\n"
        "            raise\n",
        "        except (ToolExecutionFailedError, HookAborted, RunAbandonedError):\n"
        "            # A deliberate stop: StepResult(success=False) would let the plan\n"
        "            # carry on.\n"
        "            raise\n",
    )
    _replace(
        p,
        "                except (ToolExecutionFailedError, HookAborted):\n"
        "                    # Same as the outer handler, reached via the text-tooling\n"
        "                    # fallback.\n"
        "                    raise\n",
        "                except (ToolExecutionFailedError, HookAborted, RunAbandonedError):\n"
        "                    # Same as the outer handler, reached via the text-tooling\n"
        "                    # fallback.\n"
        "                    raise\n",
    )
    _replace(
        p,
        "        for _ in range(max_step_iterations):\n"
        "            if step_timeout and start_time:\n"
        "                elapsed = time.monotonic() - start_time\n"
        "                if elapsed >= step_timeout:\n"
        "                    return last_tool_result or f\"Step timed out after {elapsed:.0f}s\"\n"
        "            answer = self.llm.call(\n",
        "        for _ in range(max_step_iterations):\n"
        "            if step_timeout and start_time:\n"
        "                elapsed = time.monotonic() - start_time\n"
        "                if elapsed >= step_timeout:\n"
        "                    return last_tool_result or f\"Step timed out after {elapsed:.0f}s\"\n"
        "            check_run_active(\"model call\")\n"
        "            answer = self.llm.call(\n",
    )
    _replace(
        p,
        "        \"\"\"Execute text-parsed tool calls with tool usage events.\"\"\"\n"
        "        args_dict = self._parse_tool_args(formatted.tool_input)\n",
        "        \"\"\"Execute text-parsed tool calls with tool usage events.\"\"\"\n"
        "        check_run_active(\"tool call\")\n"
        "        args_dict = self._parse_tool_args(formatted.tool_input)\n",
    )
    _replace(
        p,
        "        for _ in range(max_step_iterations):\n"
        "            if step_timeout and start_time:\n"
        "                elapsed = time.monotonic() - start_time\n"
        "                if elapsed >= step_timeout:\n"
        "                    return (\n"
        "                        \"\\n\\n\".join(accumulated_results)\n"
        "                        if accumulated_results\n"
        "                        else f\"Step timed out after {elapsed:.0f}s\"\n"
        "                    )\n"
        "            answer = self.llm.call(\n",
        "        for _ in range(max_step_iterations):\n"
        "            if step_timeout and start_time:\n"
        "                elapsed = time.monotonic() - start_time\n"
        "                if elapsed >= step_timeout:\n"
        "                    return (\n"
        "                        \"\\n\\n\".join(accumulated_results)\n"
        "                        if accumulated_results\n"
        "                        else f\"Step timed out after {elapsed:.0f}s\"\n"
        "                    )\n"
        "            check_run_active(\"model call\")\n"
        "            answer = self.llm.call(\n",
    )
    _replace(
        p,
        "        assistant_message, _reports = build_tool_calls_assistant_message(tool_calls)\n",
        "        check_run_active(\"tool call\")\n"
        "        assistant_message, _reports = build_tool_calls_assistant_message(tool_calls)\n",
    )


def patch_agent_utils() -> None:
    p = SRC / "utilities/agent_utils.py"
    _replace(
        p,
        "from crewai.utilities.pydantic_schema_utils import generate_model_description\n"
        "from crewai.utilities.string_utils import sanitize_tool_name\n",
        "from crewai.utilities.pydantic_schema_utils import generate_model_description\n"
        "from crewai.utilities.run_guard import check_run_active\n"
        "from crewai.utilities.string_utils import sanitize_tool_name\n",
    )
    _replace(
        p,
        "    if verbose:\n"
        "        printer.print(\n"
        "            content=\"Maximum iterations reached. Requesting final answer.\",\n",
        "    check_run_active(\"final answer request\")\n"
        "    if verbose:\n"
        "        printer.print(\n"
        "            content=\"Maximum iterations reached. Requesting final answer.\",\n",
    )
    _replace(
        p,
        "    with contextlib.suppress(EmptyLLMResponseError):\n"
        "        if answer := call():\n"
        "            return answer\n"
        "    _report_empty_llm_answer(printer, verbose, retrying=True)\n"
        "    enforce_rpm_limit(request_within_rpm_limit)\n"
        "    with contextlib.suppress(EmptyLLMResponseError):\n"
        "        if answer := call():\n"
        "            return answer\n",
        "    check_run_active(\"model call\")\n"
        "    with contextlib.suppress(EmptyLLMResponseError):\n"
        "        if answer := call():\n"
        "            return answer\n"
        "    _report_empty_llm_answer(printer, verbose, retrying=True)\n"
        "    check_run_active(\"model call retry\")\n"
        "    enforce_rpm_limit(request_within_rpm_limit)\n"
        "    with contextlib.suppress(EmptyLLMResponseError):\n"
        "        if answer := call():\n"
        "            return answer\n",
    )
    _replace(
        p,
        "    with contextlib.suppress(EmptyLLMResponseError):\n"
        "        if answer := await call():\n"
        "            return answer\n"
        "    _report_empty_llm_answer(printer, verbose, retrying=True)\n"
        "    enforce_rpm_limit(request_within_rpm_limit)\n"
        "    with contextlib.suppress(EmptyLLMResponseError):\n"
        "        if answer := await call():\n"
        "            return answer\n",
        "    check_run_active(\"model call\")\n"
        "    with contextlib.suppress(EmptyLLMResponseError):\n"
        "        if answer := await call():\n"
        "            return answer\n"
        "    _report_empty_llm_answer(printer, verbose, retrying=True)\n"
        "    check_run_active(\"model call retry\")\n"
        "    enforce_rpm_limit(request_within_rpm_limit)\n"
        "    with contextlib.suppress(EmptyLLMResponseError):\n"
        "        if answer := await call():\n"
        "            return answer\n",
    )
    _replace(
        p,
        "    with _prepare_llm_call(\n"
        "        executor_context, messages, printer, verbose=verbose\n"
        "    ) as prepared_messages:\n"
        "        if (\n"
        "            executor_context is not None\n"
        "            and getattr(executor_context, \"respect_context_window\", False)\n"
        "            and _proactively_summarize_context(\n",
        "    check_run_active(\"model call\")\n"
        "    with _prepare_llm_call(\n"
        "        executor_context, messages, printer, verbose=verbose\n"
        "    ) as prepared_messages:\n"
        "        if (\n"
        "            executor_context is not None\n"
        "            and getattr(executor_context, \"respect_context_window\", False)\n"
        "            and _proactively_summarize_context(\n",
    )
    _replace(
        p,
        "    with _prepare_llm_call(\n"
        "        executor_context, messages, printer, verbose=verbose\n"
        "    ) as prepared_messages:\n"
        "        if (\n"
        "            executor_context is not None\n"
        "            and getattr(executor_context, \"respect_context_window\", False)\n"
        "            and await asyncio.to_thread(\n",
        "    check_run_active(\"model call\")\n"
        "    with _prepare_llm_call(\n"
        "        executor_context, messages, printer, verbose=verbose\n"
        "    ) as prepared_messages:\n"
        "        if (\n"
        "            executor_context is not None\n"
        "            and getattr(executor_context, \"respect_context_window\", False)\n"
        "            and await asyncio.to_thread(\n",
    )
    _replace(
        p,
        "    from crewai.hooks.tool_hooks import (\n"
        "        ToolCallHookContext,\n"
        "        run_after_tool_call_hooks,\n"
        "        run_before_tool_call_hooks,\n"
        "    )\n"
        "\n"
        "    info = extract_tool_call_info(tool_call)\n",
        "    from crewai.hooks.tool_hooks import (\n"
        "        ToolCallHookContext,\n"
        "        run_after_tool_call_hooks,\n"
        "        run_before_tool_call_hooks,\n"
        "    )\n"
        "\n"
        "    check_run_active(\"tool call\")\n"
        "    info = extract_tool_call_info(tool_call)\n",
    )


def patch_tool_usage() -> None:
    p = SRC / "tools/tool_usage.py"
    _replace(
        p,
        "from crewai.utilities.i18n import I18N_DEFAULT\n"
        "from crewai.utilities.string_utils import sanitize_tool_name\n",
        "from crewai.utilities.i18n import I18N_DEFAULT\n"
        "from crewai.utilities.run_guard import RunAbandonedError, check_run_active\n"
        "from crewai.utilities.string_utils import sanitize_tool_name\n",
    )
    _replace(
        p,
        "    def use(\n"
        "        self, calling: ToolCalling | InstructorToolCalling, tool_string: str\n"
        "    ) -> str:\n"
        "        if isinstance(calling, ToolUsageError):\n",
        "    def use(\n"
        "        self, calling: ToolCalling | InstructorToolCalling, tool_string: str\n"
        "    ) -> str:\n"
        "        check_run_active(\"tool call\")\n"
        "        if isinstance(calling, ToolUsageError):\n",
    )
    _replace(
        p,
        "        Returns:\n"
        "            The result of the tool execution as a string.\n"
        "        \"\"\"\n"
        "        if isinstance(calling, ToolUsageError):\n"
        "            error = calling.message\n"
        "            if self.agent and self.agent.verbose:\n"
        "                PRINTER.print(content=f\"\\n\\n{error}\\n\", color=\"red\")\n"
        "            if self.task:\n"
        "                self.task.increment_tools_errors()\n"
        "            return error\n"
        "\n"
        "        try:\n"
        "            tool = self._select_tool(calling.tool_name)\n"
        "        except Exception as e:\n"
        "            error = getattr(e, \"message\", str(e))\n"
        "            if self.task:\n"
        "                self.task.increment_tools_errors()\n"
        "            if self.agent and self.agent.verbose:\n"
        "                PRINTER.print(content=f\"\\n\\n{error}\\n\", color=\"red\")\n"
        "            return error\n"
        "\n"
        "        if (\n"
        "            isinstance(tool, CrewStructuredTool)\n"
        "            and sanitize_tool_name(tool.name)\n"
        "            == sanitize_tool_name(I18N_DEFAULT.tools(\"add_image\")[\"name\"])  # type: ignore\n"
        "        ):\n"
        "            try:\n"
        "                return await self._ause(\n",
        "        Returns:\n"
        "            The result of the tool execution as a string.\n"
        "        \"\"\"\n"
        "        check_run_active(\"tool call\")\n"
        "        if isinstance(calling, ToolUsageError):\n"
        "            error = calling.message\n"
        "            if self.agent and self.agent.verbose:\n"
        "                PRINTER.print(content=f\"\\n\\n{error}\\n\", color=\"red\")\n"
        "            if self.task:\n"
        "                self.task.increment_tools_errors()\n"
        "            return error\n"
        "\n"
        "        try:\n"
        "            tool = self._select_tool(calling.tool_name)\n"
        "        except Exception as e:\n"
        "            error = getattr(e, \"message\", str(e))\n"
        "            if self.task:\n"
        "                self.task.increment_tools_errors()\n"
        "            if self.agent and self.agent.verbose:\n"
        "                PRINTER.print(content=f\"\\n\\n{error}\\n\", color=\"red\")\n"
        "            return error\n"
        "\n"
        "        if (\n"
        "            isinstance(tool, CrewStructuredTool)\n"
        "            and sanitize_tool_name(tool.name)\n"
        "            == sanitize_tool_name(I18N_DEFAULT.tools(\"add_image\")[\"name\"])  # type: ignore\n"
        "        ):\n"
        "            try:\n"
        "                return await self._ause(\n",
    )
    _replace(
        p,
        "            try:\n"
        "                return self._use(tool_string=tool_string, tool=tool, calling=calling)\n"
        "\n"
        "            except Exception as e:\n",
        "            try:\n"
        "                return self._use(tool_string=tool_string, tool=tool, calling=calling)\n"
        "\n"
        "            except RunAbandonedError:\n"
        "                raise\n"
        "            except Exception as e:\n",
    )
    _replace(
        p,
        "            try:\n"
        "                return await self._ause(\n"
        "                    tool_string=tool_string, tool=tool, calling=calling\n"
        "                )\n"
        "            except Exception as e:\n",
        "            try:\n"
        "                return await self._ause(\n"
        "                    tool_string=tool_string, tool=tool, calling=calling\n"
        "                )\n"
        "            except RunAbandonedError:\n"
        "                raise\n"
        "            except Exception as e:\n",
    )
    _replace(
        p,
        "        if self._check_tool_repeated_usage(calling=calling):\n"
        "            try:\n"
        "                result = I18N_DEFAULT.errors(\"task_repeated_usage\").format(\n"
        "                    tool_names=self.tools_names\n"
        "                )\n"
        "                self.last_raw_result = result\n"
        "                self._telemetry.tool_repeated_usage(\n"
        "                    llm=self.function_calling_llm,\n"
        "                    tool_name=sanitize_tool_name(tool.name),\n"
        "                    attempts=self._run_attempts,\n"
        "                )\n"
        "                return self._format_result(result=result)\n"
        "            except Exception:\n"
        "                if self.task:\n"
        "                    self.task.increment_tools_errors()\n"
        "\n"
        "        started_at = time.time()\n",
        "        check_run_active(\"tool call\")\n"
        "        if self._check_tool_repeated_usage(calling=calling):\n"
        "            try:\n"
        "                result = I18N_DEFAULT.errors(\"task_repeated_usage\").format(\n"
        "                    tool_names=self.tools_names\n"
        "                )\n"
        "                self.last_raw_result = result\n"
        "                self._telemetry.tool_repeated_usage(\n"
        "                    llm=self.function_calling_llm,\n"
        "                    tool_name=sanitize_tool_name(tool.name),\n"
        "                    attempts=self._run_attempts,\n"
        "                )\n"
        "                return self._format_result(result=result)\n"
        "            except Exception:\n"
        "                if self.task:\n"
        "                    self.task.increment_tools_errors()\n"
        "\n"
        "        started_at = time.time()\n",
        count=2,
    )
    _replace(
        p,
        "                        except Exception:\n"
        "                            arguments = calling.arguments\n"
        "                            result = await tool.ainvoke(\n"
        "                                input=arguments, config=fingerprint_config\n"
        "                            )\n",
        "                        except RunAbandonedError:\n"
        "                            raise\n"
        "                        except Exception:\n"
        "                            check_run_active(\"tool retry\")\n"
        "                            arguments = calling.arguments\n"
        "                            result = await tool.ainvoke(\n"
        "                                input=arguments, config=fingerprint_config\n"
        "                            )\n",
    )
    _replace(
        p,
        "                        except Exception:\n"
        "                            arguments = calling.arguments\n"
        "                            result = tool.invoke(\n"
        "                                input=arguments, config=fingerprint_config\n"
        "                            )\n",
        "                        except RunAbandonedError:\n"
        "                            raise\n"
        "                        except Exception:\n"
        "                            check_run_active(\"tool retry\")\n"
        "                            arguments = calling.arguments\n"
        "                            result = tool.invoke(\n"
        "                                input=arguments, config=fingerprint_config\n"
        "                            )\n",
    )
    _replace(
        p,
        "                except Exception as e:\n"
        "                    self.on_tool_error(tool=tool, tool_calling=calling, e=e)\n",
        "                except RunAbandonedError:\n"
        "                    raise\n"
        "                except Exception as e:\n"
        "                    self.on_tool_error(tool=tool, tool_calling=calling, e=e)\n",
        count=2,
    )
    _replace(
        p,
        "        if should_retry:\n"
        "            return await self.ause(calling=calling, tool_string=tool_string)\n",
        "        if should_retry:\n"
        "            check_run_active(\"tool retry\")\n"
        "            return await self.ause(calling=calling, tool_string=tool_string)\n",
    )
    _replace(
        p,
        "        if should_retry:\n"
        "            return self.use(calling=calling, tool_string=tool_string)\n",
        "        if should_retry:\n"
        "            check_run_active(\"tool retry\")\n"
        "            return self.use(calling=calling, tool_string=tool_string)\n",
    )


def patch_base_agent_tools() -> None:
    p = SRC / "tools/agent_tools/base_agent_tools.py"
    _replace(
        p,
        "from crewai.utilities.i18n import I18N_DEFAULT\n",
        "from crewai.utilities.i18n import I18N_DEFAULT\n"
        "from crewai.utilities.run_guard import RunAbandonedError\n",
    )
    _replace(
        p,
        "            return selected_agent.execute_task(task_with_assigned_agent, context)\n"
        "        except Exception as e:\n",
        "            return selected_agent.execute_task(task_with_assigned_agent, context)\n"
        "        except RunAbandonedError:\n"
        "            raise\n"
        "        except Exception as e:\n",
    )


def patch_reasoning_handler() -> None:
    p = SRC / "utilities/reasoning_handler.py"
    _replace(
        p,
        "from crewai.utilities.planning_types import PlanStep\n"
        "from crewai.utilities.string_utils import sanitize_tool_name\n",
        "from crewai.utilities.planning_types import PlanStep\n"
        "from crewai.utilities.run_guard import RunAbandonedError, check_run_active\n"
        "from crewai.utilities.string_utils import sanitize_tool_name\n",
    )
    _replace(
        p,
        "        plan, steps, ready = self._create_initial_plan()\n",
        "        check_run_active(\"planning\")\n"
        "        plan, steps, ready = self._create_initial_plan()\n",
    )
    _replace(
        p,
        "        planning_prompt = self._create_planning_prompt()\n",
        "        check_run_active(\"initial plan\")\n"
        "        planning_prompt = self._create_planning_prompt()\n",
    )
    _replace(
        p,
        "        while not ready and (max_attempts is None or attempt < max_attempts):\n"
        "            attempt += 1\n",
        "        while not ready and (max_attempts is None or attempt < max_attempts):\n"
        "            check_run_active(\"plan refinement\")\n"
        "            attempt += 1\n",
    )
    _replace(
        p,
        "        self.logger.debug(f\"Using function calling for {plan_type} planning\")\n",
        "        check_run_active(\"planning model call\")\n"
        "        self.logger.debug(f\"Using function calling for {plan_type} planning\")\n",
    )
    _replace(
        p,
        "        except HookAborted:\n"
        "            raise\n"
        "        except Exception as e:\n"
        "            self.logger.warning(\n",
        "        except (HookAborted, RunAbandonedError):\n"
        "            raise\n"
        "        except Exception as e:\n"
        "            self.logger.warning(\n",
    )
    _replace(
        p,
        "            try:\n"
        "                system_prompt = self._get_system_prompt()\n"
        "\n"
        "                fallback_response = self.llm.call(\n",
        "            try:\n"
        "                system_prompt = self._get_system_prompt()\n"
        "\n"
        "                check_run_active(\"planning fallback model call\")\n"
        "                fallback_response = self.llm.call(\n",
    )
    _replace(
        p,
        "            except HookAborted:\n"
        "                raise\n"
        "            except Exception as inner_e:\n",
        "            except (HookAborted, RunAbandonedError):\n"
        "                raise\n"
        "            except Exception as inner_e:\n",
    )
    _replace(
        p,
        "        system_prompt = self._get_system_prompt()\n"
        "\n"
        "        response = self.llm.call(\n",
        "        check_run_active(\"planning model call\")\n"
        "        system_prompt = self._get_system_prompt()\n"
        "\n"
        "        response = self.llm.call(\n",
    )


def main() -> None:
    (SRC / "utilities/run_guard.py").write_text(RUN_GUARD)
    patch_agent_core()
    patch_crew()
    patch_agent_executor()
    patch_step_executor()
    patch_agent_utils()
    patch_tool_usage()
    patch_base_agent_tools()
    patch_reasoning_handler()
    print("Applied run guard patches")


if __name__ == "__main__":
    main()
