"""Local Streamlit adapter. Compute and storage stay in the application service."""
from __future__ import annotations

import re
import sqlite3
from typing import Any

import streamlit as st

from workbench.core.task_manager import TaskManagerError


_STATUS = {
    "queued": "排队", "running": "运行中", "succeeded": "完成", "cancelled": "取消",
    "failed": "失败", "timed_out": "超时", "lost": "工作进程失联",
}


def _manager():
    from workbench.core.research_jobs import local_manager
    return local_manager()


def _state_key(key: str) -> str:
    return key + "_task_id"


def current_id(key: str) -> str:
    return str(st.session_state.get(_state_key(key)) or "")


def is_active(key: str) -> bool:
    task_id = current_id(key)
    view = _manager().get(task_id, owner="local") if task_id else None
    return view is not None and not view.is_terminal


def submit(key: str, handler: str, payload: dict[str, Any], *, timeout_s: float) -> str:
    manager = _manager()
    current = current_id(key)
    task = manager.get(current, owner="local") if current else None
    if task is not None and not task.is_terminal:
        from workbench.core.task_manager import TaskRejected
        raise TaskRejected("TASK_ACTIVE", "该面板已有排队或运行中的任务。")
    task = manager.create(handler, payload, timeout_s=timeout_s, owner="local")
    st.session_state[_state_key(key)] = task.id
    return task.id


def _show_status(manager, view, key: str) -> None:
    message = "状态：%s" % _STATUS.get(view.status, view.status)
    if view.progress_message:
        message += " · " + view.progress_message
    st.progress(min(1.0, max(0.0, float(view.progress or 0))), text=message)
    if view.cancel_requested and not view.is_terminal:
        st.caption("已请求取消；是否取消由工作进程在安全点确认。")
    if not view.is_terminal:
        if st.button("取消任务", key=key + "_cancel", disabled=view.cancel_requested or view.commit_state == "committed"):
            manager.cancel(view.id, owner="local")
            st.rerun()
    elif view.status != "succeeded":
        st.warning("%s：%s · %s" % (message, view.error_code or "—", view.error_message or "—"))
        if view.commit_state in ("unknown", "committing", "committed"):
            st.caption("提交状态：%s。确认本地归档或更新记录再重跑。" % view.commit_state)
        logs = manager.logs(view.id, owner="local", limit=12)
        if logs:
            with st.expander("任务日志（前 12 条）"):
                for entry in logs:
                    st.text(str(entry.get("message") or "") if isinstance(entry, dict) else str(getattr(entry, "message", entry)))


def _live(manager, task_id: str, key: str) -> None:
    def render() -> None:
        view = manager.get(task_id, owner="local")
        if view is None or view.is_terminal:
            st.rerun(scope="app")
            return
        _show_status(manager, view, key)
    if hasattr(st, "fragment"):
        st.fragment(run_every=1.5)(render)()
    else:
        view = manager.get(task_id, owner="local")
        if view is not None:
            _show_status(manager, view, key)
        st.button("刷新状态", key=key + "_refresh")


def _panel(key: str, handler: str) -> tuple[str, dict[str, Any]] | None:
    task_id = current_id(key)
    with st.expander("恢复已有任务"):
        candidate = st.text_input("本地任务 ID", key=key + "_recover_id").strip()
        if st.button("读取任务", key=key + "_recover"):
            candidate = candidate.lower()
            view = _manager().get(candidate, owner="local") if re.fullmatch(r"[0-9a-f]{32}", candidate) else None
            if view is None or view.handler != handler:
                st.warning("找不到该类型的本地任务；请核对 ID。")
            else:
                task_id = candidate
                st.session_state[_state_key(key)] = task_id
                st.session_state.pop(key + "_displayed", None)
    if not task_id:
        return None
    manager = _manager()
    view = manager.get(task_id, owner="local")
    if view is None or view.handler != handler:
        st.warning("当前面板的任务记录已不存在。")
        return None
    st.caption("本地任务 ID：%s" % task_id)
    if not view.is_terminal:
        _live(manager, task_id, key)
    else:
        _show_status(manager, view, key)
        if st.button("清除任务状态", key=key + "_clear"):
            st.session_state.pop(_state_key(key), None)
            st.rerun()
        if view.status == "succeeded" and st.session_state.get(key + "_displayed") != task_id:
            result = manager.result(task_id, owner="local")
            if not result or not result.ok or not isinstance(result.value, dict):
                st.warning("任务已结束，但完整结果不可读取（可能已被清理）。")
            else:
                return task_id, result.value
    return None


def panel(key: str, handler: str) -> tuple[str, dict[str, Any]] | None:
    try:
        return _panel(key, handler)
    except (OSError, sqlite3.Error, TaskManagerError) as exc:
        st.error("无法读取本地队列：%s" % exc)
        return None


def consume(key: str, task_id: str) -> None:
    st.session_state[key + "_displayed"] = task_id
