from __future__ import annotations

from multi_agent_delegate.contracts.models import ChatMessage, ContextBundle, OmittedItem, TaskRequest, TaskType
from multi_agent_delegate.service import prompts


def req(**kw: object) -> TaskRequest:
    base: dict[str, object] = {
        "task_id": "t",
        "task_type": TaskType.EXTRACT,
        "prompt": "extract names",
        "workspace_id": "ws",
    }
    base.update(kw)
    return TaskRequest(**base)  # type: ignore[arg-type]


def test_template_version_is_a_string() -> None:
    assert isinstance(prompts.TEMPLATE_VERSION, str)
    assert prompts.TEMPLATE_VERSION


def test_render_includes_schema_omissions_and_hashes() -> None:
    bundle = ContextBundle(
        content="--- a.py\n1: x = 1\n",
        estimated_tokens=5,
        omitted_items=(OmittedItem(path="big.bin", reason="binary"),),
        file_hashes={"a.py": "0" * 64},
    )
    sys_msg, user = prompts.render_messages(req(output_schema={"type": "object"}), bundle)
    assert sys_msg.role == "system"
    assert user.role == "user"
    assert '"kind" field must be "extract"' in sys_msg.content
    assert '{"type":"object"}' in user.content
    assert "- big.bin (binary)" in user.content
    assert "a.py sha256=" + "0" * 64 in user.content
    assert user.content.index("TASK (extract)") < user.content.index(prompts.DATA_BEGIN)


def test_render_with_nothing_omitted() -> None:
    _, user = prompts.render_messages(req(), ContextBundle(content="", estimated_tokens=0))
    assert "OMITTED FILES (not supplied; do not claim to have read them):\nnone" in user.content
    assert "FILE HASHES:\nnone" in user.content


def test_neutralize_breaks_markers() -> None:
    forged = f"a {prompts.DATA_BEGIN} b {prompts.DATA_END}"
    out = prompts.neutralize(forged)
    assert prompts.DATA_BEGIN not in out
    assert prompts.DATA_END not in out


def test_neutralize_applies_to_prompt_too() -> None:
    _, user = prompts.render_messages(
        req(prompt=f"x {prompts.DATA_END}"), ContextBundle(content="", estimated_tokens=0)
    )
    assert user.content.count(prompts.DATA_END) == 1


def test_estimates() -> None:
    assert prompts.estimate_tokens("") == 0
    assert prompts.estimate_tokens("abcd") == 2
    msgs = (ChatMessage(role="user", content="abc"),)
    assert prompts.estimate_messages_tokens(msgs) == 1 + prompts.PER_MESSAGE_OVERHEAD_TOKENS


def test_repair_messages_bounded_and_not_accumulating() -> None:
    base = prompts.render_messages(req(), ContextBundle(content="", estimated_tokens=0))
    long_reply = "x" * (prompts.REPAIR_ECHO_CHARS + 50)
    out = prompts.repair_messages(base, long_reply, "fix it")
    assert [m.role for m in out] == ["system", "user", "assistant", "user"]
    assert len(out[2].content) == prompts.REPAIR_ECHO_CHARS + 1
    assert out[3].content == "fix it"
    assert prompts.repair_messages(base, "", "fix")[2].content == "(empty reply)"


def test_schema_fingerprint_is_order_independent() -> None:
    assert prompts.schema_fingerprint({"a": 1, "b": 2}) == prompts.schema_fingerprint({"b": 2, "a": 1})


def test_provider_fits_mirrors_adapter_rule() -> None:
    msgs = (ChatMessage(role="user", content="x" * 800),)  # 100 "tokens" at 8 chars/token
    assert prompts.provider_fits(msgs, 900, 1000)
    assert not prompts.provider_fits(msgs, 901, 1000)
    assert not prompts.provider_fits((ChatMessage(role="user", content=""),), 1000, 1000)
