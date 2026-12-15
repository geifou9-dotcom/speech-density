"""Apply one request's human annotations without mutating model predictions."""

from pydantic import BaseModel, ConfigDict, Field

from . import value


class Correction(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    id: int = Field(ge=0)
    text: str = Field(min_length=1, max_length=4000)
    role: str
    duplicate_of: int | None


class ReviewError(ValueError):
    """A correction is inconsistent with the current clauses or another correction."""


class ReviewUnavailable(RuntimeError):
    """The selected semantic model cannot supply clause roles."""


def apply_corrections(rows: list[list[dict]], corrections: list[Correction]) -> list[list[dict]]:
    """Resolve edits chronologically, preserving direct links to earlier originals.

    Explicit links must be valid in the *final* report. Automatic links follow
    a reclassified or merged original. When an original becomes non-informative,
    the first remaining automatic repeat takes its place for the rest of its group.
    """
    result = [[dict(item) for item in row] for row in rows]
    items = [item for row in result for item in row]
    edits = {}
    for edit in corrections:
        if edit.id in edits:
            raise ReviewError("同一分句不能提交多次纠正")
        if edit.id >= len(items) or items[edit.id]["text"] != edit.text:
            raise ReviewError("分句编号或原文与当前转写不一致，请重新分析后再纠正")
        if edit.role not in value.ROLES:
            raise ReviewError("请选择有效的分句类别")
        if edit.duplicate_of is not None:
            if not 0 <= edit.duplicate_of < edit.id:
                raise ReviewError("复述只能指向更早的原句")
            if edit.role == "other":
                raise ReviewError("其他类分句不能标为复述")
        edits[edit.id] = edit

    promoted = {}
    for item in items:
        index = item["id"]
        if "related_ids" in item:
            remaining = [
                r
                for r in item["related_ids"]
                if items[r]["duplicate_of"] is None and items[r]["role"] != "other"
            ]
            if remaining:
                item["related_ids"] = remaining
            else:
                item.pop("related_ids")
        edit = edits.get(index)
        if edit is not None:
            role, ref = edit.role, edit.duplicate_of
            if ref is not None:
                origin = items[ref]
                if origin["role"] == "other" or origin["duplicate_of"] is not None:
                    raise ReviewError("复述必须直接指向有信息的原句，不能指向其他类或复述")
                if role != origin["role"]:
                    raise ReviewError("复述与原句的类别必须一致，请同步更新相关分句")
            item["reviewed"] = True
        else:
            role, ref = item["role"], item["duplicate_of"]
            if ref is None:
                continue
            origin = items[ref]
            if origin["role"] == "other":
                if ref not in promoted:
                    promoted[ref] = index
                    ref = None
                else:
                    ref = promoted[ref]
            elif origin["duplicate_of"] is not None:
                ref = origin["duplicate_of"]
            if ref is not None:
                role = items[ref]["role"]
        if ref is None:
            item.pop("match_method", None)
        elif edit is not None or ref != item["duplicate_of"]:
            item["match_method"] = "reviewed"
        item.update(
            role=role,
            kind=value.KINDS[role],
            duplicate_of=ref,
            value_weight=0.0 if ref is not None else value.VALUES[role],
        )
    return result
