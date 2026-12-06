"""Dynamic grouping entry point.

Scans Telegram chats, exports a compact digest of each chat's content
(title / description / recent messages) for offline classification, then
applies agent-made decisions to produce groups.draft.json + review CSV.

This bypasses the external AI API entirely: the classification step is done
by the agent reading the digest, per user request ("动态分组").

Subcommands:
  scan   Connect Telegram, scan folders + chats with recent messages,
         save chats_info.json / folders_info.json / dynamic_digest.json
  apply  Read my_classification.json (agent decisions) and build
         groups.draft.json, classification_review.csv, classification_memory.csv
  write  Write the approved draft into Telegram folders (guarded by confirm)

Usage:
  python dynamic_group.py scan
  # agent reads data/dynamic_digest.json and writes data/my_classification.json
  python dynamic_group.py apply
  python dynamic_group.py write            # interactive confirm
  python dynamic_group.py write --yes      # skip confirm (use with care)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

from app.classification import (  # noqa: E402
    export_classification_memory_csv,
    export_classification_review_csv,
    normalize_groups_data,
    validate_reference_integrity,
)
from app.config import ConfigError, ensure_runtime_dirs, load_config  # noqa: E402
from app.telegram import client as tg_client  # noqa: E402
from app.telegram.session_lock import (  # noqa: E402
    acquire_session_run_lock,
    release_session_run_lock,
    safe_disconnect_client,
)

DIGEST_NAME = "dynamic_digest.json"
DECISIONS_NAME = "my_classification.json"
DIGEST_DESC_LIMIT = 300
DIGEST_MSG_LIMIT = 200
DIGEST_MESSAGES_PER_CHAT = 5


def _runtime_files(data_dir: Path) -> dict[str, Path]:
    data_dir = data_dir.resolve()
    return {
        "draft": data_dir / "groups.draft.json",
        "chats": data_dir / "chats_info.json",
        "folders": data_dir / "folders_info.json",
        "digest": data_dir / DIGEST_NAME,
        "decisions": data_dir / DECISIONS_NAME,
        "review_csv": data_dir / "classification_review.csv",
        "memory": data_dir / "classification_memory.csv",
    }


def _load_json(path: Path):
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None
    except json.JSONDecodeError as exc:
        raise SystemExit(f"JSON 解析失败 {path}: {exc}") from exc


def _print_digest_summary(digest: dict) -> None:
    print(f"\n=== 摘要已导出: {digest['count']} 个聊天, {len(digest['folders'])} 个文件夹 ===")
    print("下一步: 阅读 data/dynamic_digest.json, 写入 data/my_classification.json, 然后运行 apply")
    for folder in digest["folders"]:
        print(f"- 文件夹 {folder['id']}: {folder['title']} (现有 {folder['existing_peers']} 个聊天)")


async def cmd_scan(config) -> int:
    ensure_runtime_dirs(config.paths)
    files = _runtime_files(config.paths.data_dir)

    lock_file = acquire_session_run_lock(config.telegram.session_name, config.paths.sessions_dir)
    client = None
    try:
        await tg_client.ensure_session_exists(
            config.telegram.session_name, config.paths.sessions_dir
        )
        client = tg_client.create_client_with_retry(
            api_id=config.telegram.api_id,
            api_hash=config.telegram.api_hash,
            session_name=config.telegram.session_name,
            sessions_dir=config.paths.sessions_dir,
        )
        session_file = config.paths.sessions_dir / f"{config.telegram.session_name}.session"
        if not await tg_client.start_client_or_report_locked(client, session_file):
            return 1
        me = await client.get_me()
        print(f"Telegram 连接成功: {me.username or me.first_name or me.id}")

        folders = await tg_client.get_existing_folders(client)
        if not folders:
            print("未读到任何 Telegram 文件夹，请先在客户端手动创建至少一个。")
            return 1
        tg_client.save_folders_info(folders, files["folders"])
        print(f"文件夹: {len(folders)} 个")
        for folder in folders:
            print(f"- [{folder['id']}] {folder['title']}")

        print("正在扫描聊天（含最近消息），可能需要几分钟...")
        chats, dialog_map = await tg_client.collect_chats_for_ai(
            client,
            progress_every=10,
            recent_message_limit=DIGEST_MESSAGES_PER_CHAT,
            channel_recent_message_limit=3,
            scan_delay_seconds=config.telegram_scan_delay_seconds,
            fetch_full_info=True,
            partial_save_filename=files["chats"],
            partial_save_every=config.telegram_cache_save_every,
            concurrency=config.telegram_scan_concurrency,
        )
        tg_client.save_chats_info(chats, files["chats"])
        print(f"扫描完成: {len(chats)} 个聊天")

        digest = {
            "account": me.username or str(me.id),
            "folders": [
                {
                    "id": folder["id"],
                    "title": folder["title"],
                    "existing_peers": len(folder.get("existing_peers") or []),
                }
                for folder in folders
            ],
            "chats": [
                {
                    "chat_id": chat["chat_id"],
                    "title": chat.get("title", ""),
                    "type": chat.get("type", ""),
                    "username": chat.get("username", ""),
                    "description": (chat.get("description") or "")[:DIGEST_DESC_LIMIT],
                    "last_message": (chat.get("last_message") or "")[:DIGEST_DESC_LIMIT],
                    "participant_count": chat.get("participant_count", 0),
                    "recent_messages": [
                        msg[:DIGEST_MSG_LIMIT] for msg in (chat.get("recent_messages") or [])[:DIGEST_MESSAGES_PER_CHAT]
                    ],
                }
                for chat in chats
            ],
        }
        digest["count"] = len(digest["chats"])
        tg_client.save_json_file(files["digest"], digest)
        _print_digest_summary(digest)
        return 0
    finally:
        await safe_disconnect_client(client)
        release_session_run_lock(lock_file)


def _validate_decisions(decisions: dict, folders: list, chats: list) -> tuple[dict, list[str], list[str]]:
    folder_by_id = {int(f["id"]): f for f in folders}
    chat_by_id = {}
    for chat in chats:
        try:
            chat_by_id[int(chat["chat_id"])] = chat
        except (TypeError, ValueError):
            continue

    errors: list[str] = []
    normalized_chats: dict[int, dict] = {}
    for group in decisions.get("groups", []):
        folder_id = group.get("folder_id")
        folder_title = group.get("folder_title", "")
        try:
            folder_id = int(folder_id)
        except (TypeError, ValueError):
            errors.append(f"文件夹 ID 非法: {folder_id!r}")
            continue
        if folder_id not in folder_by_id:
            errors.append(f"文件夹 {folder_id} 不存在（可用: {sorted(folder_by_id)}）")
            continue
        if folder_title and folder_title != folder_by_id[folder_id]["title"]:
            print(f"提示: 文件夹标题 {folder_title!r} 与 Telegram 中的 {folder_by_id[folder_id]['title']!r} 不一致，已按 ID 采用后者。")
        for item in group.get("chats", []):
            try:
                chat_id = int(item.get("chat_id"))
            except (TypeError, ValueError):
                errors.append(f"chat_id 非法: {item.get('chat_id')!r}")
                continue
            if chat_id not in chat_by_id:
                errors.append(f"chat_id={chat_id} 不在扫描结果中")
                continue
            if chat_id in normalized_chats:
                errors.append(f"chat_id={chat_id} 被分配到多个文件夹")
                continue
            normalized_chats[chat_id] = {
                "folder_id": folder_id,
                "folder_title": folder_by_id[folder_id]["title"],
                "chat": item,
            }
    return normalized_chats, errors, sorted(chat_by_id)


def cmd_apply(data_dir: Path) -> int:
    files = _runtime_files(data_dir)

    chats_raw = _load_json(files["chats"])
    folders_raw = _load_json(files["folders"])
    decisions_raw = _load_json(files["decisions"])
    if not chats_raw:
        print(f"缺少 {files['chats']}，请先运行 scan。")
        return 1
    if not folders_raw:
        print(f"缺少 {files['folders']}，请先运行 scan。")
        return 1
    if not decisions_raw:
        print(f"缺少 {files['decisions']}，请先按 dynamic_digest.json 写好分类决策。")
        return 1

    chats = chats_raw.get("chats", chats_raw) if isinstance(chats_raw, dict) else chats_raw
    folders = folders_raw.get("folders", folders_raw) if isinstance(folders_raw, dict) else folders_raw

    normalized, errors, all_chat_ids = _validate_decisions(decisions_raw, folders, chats)
    if errors:
        print("决策校验失败:")
        for err in errors:
            print(f"- {err}")
        return 1

    groups: dict[int, dict] = {}
    for chat_id, entry in normalized.items():
        folder_id = entry["folder_id"]
        group = groups.setdefault(
            folder_id,
            {"folder_id": folder_id, "folder_title": entry["folder_title"], "chats": []},
        )
        item = entry["chat"]
        group["chats"].append(
            {
                "chat_id": chat_id,
                "type": entry["chat"].get("type", "UNKNOWN"),
                "confidence": item.get("confidence", "manual"),
                "reason": item.get("reason", "动态分组"),
            }
        )

    draft = normalize_groups_data({"categorized": list(groups.values())})
    valid_folder_ids = {int(f["id"]) for f in folders}
    valid_chat_ids = set(all_chat_ids)
    integrity_errors = validate_reference_integrity(draft, valid_folder_ids, valid_chat_ids)
    if integrity_errors:
        print("草稿引用校验失败:")
        for err in integrity_errors:
            print(f"- {err}")
        return 1

    tg_client.save_json_file(files["draft"], draft)
    export_classification_review_csv(files["review_csv"], draft, chats)
    memory_count = export_classification_memory_csv(files["memory"], draft, chats)

    print(f"草稿已生成: {files['draft']}")
    print(f"审核 CSV: {files['review_csv']}")
    print(f"分类记忆: {files['memory']}（{memory_count} 条）")
    print(f"共 {len(normalized)} 个聊天分入 {len(groups)} 个文件夹:")
    for group in draft["categorized"]:
        print(f"- [{group['folder_id']}] {group['folder_title']}: {len(group['chats'])} 个")
    unassigned = len(all_chat_ids) - len(normalized)
    if unassigned:
        print(f"未分类聊天: {unassigned} 个（留在 Telegram 默认位置）")
    print("下一步: 检查草稿后运行 write 写回 Telegram。")
    return 0


async def cmd_write(config, assume_yes: bool = False, rebuild: bool = False) -> int:
    ensure_runtime_dirs(config.paths)
    files = _runtime_files(config.paths.data_dir)

    draft = _load_json(files["draft"])
    chats_raw = _load_json(files["chats"])
    folders_raw = _load_json(files["folders"])
    if not (draft and chats_raw and folders_raw):
        print("缺少草稿或扫描缓存，请先运行 scan + apply。")
        return 1

    chats = chats_raw.get("chats", chats_raw) if isinstance(chats_raw, dict) else chats_raw
    folders = folders_raw.get("folders", folders_raw) if isinstance(folders_raw, dict) else folders_raw

    print("写入预览:")
    for group in draft.get("categorized", []):
        examples = []
        for item in group.get("chats", [])[:3]:
            chat = next((c for c in chats if int(c.get("chat_id", 0)) == item["chat_id"]), None)
            examples.append(chat.get("title", str(item["chat_id"])) if chat else str(item["chat_id"]))
        print(f"- [{group['folder_id']}] {group['folder_title']}: +{len(group['chats'])}（示例: {', '.join(examples)}）")

    if not assume_yes:
        answer = input("确认把分类结果写入 Telegram 文件夹吗？(y/N): ").strip().lower()
        if answer not in {"y", "yes"}:
            print("已取消，未写入 Telegram。")
            return 1
    elif rebuild:
        print("--yes 与 --rebuild 同时使用，将先清空再重建。")

    lock_file = acquire_session_run_lock(config.telegram.session_name, config.paths.sessions_dir)
    client = None
    try:
        await tg_client.ensure_session_exists(config.telegram.session_name, config.paths.sessions_dir)
        client = tg_client.create_client_with_retry(
            api_id=config.telegram.api_id,
            api_hash=config.telegram.api_hash,
            session_name=config.telegram.session_name,
            sessions_dir=config.paths.sessions_dir,
        )
        session_file = config.paths.sessions_dir / f"{config.telegram.session_name}.session"
        if not await tg_client.start_client_or_report_locked(client, session_file):
            return 1

        dialog_map = await tg_client.collect_dialog_map(client)
        snapshot_path = None
        if rebuild:
            from app.runtime.preview import snapshot_folders

            snapshot_path = snapshot_folders(config.paths.data_dir, folders)
            print(f"清空前快照: {snapshot_path}")
            await tg_client.clear_existing_folders(client, folders)

        report = await tg_client.update_folders_with_categorization(
            client=client,
            categorized_data=draft,
            dialog_map=dialog_map,
            existing_folders=folders,
            folders_were_cleared=rebuild,
        )
        print(f"Telegram 写入完成: 成功 {report.get('updated', 0)} 个文件夹")
        if report.get("failed_folders"):
            print(f"失败文件夹: {report['failed_folders']}")
        if report.get("missing_chats"):
            print(f"缺失聊天数: {len(report['missing_chats'])}")
        if snapshot_path:
            print(f"回滚快照: {snapshot_path}")
        return 0
    finally:
        await safe_disconnect_client(client)
        release_session_run_lock(lock_file)


def main() -> int:
    parser = argparse.ArgumentParser(description="动态分组：扫描 → 人工(agent)分类 → 写回")
    parser.add_argument("command", choices=["scan", "apply", "write"], help="执行阶段")
    parser.add_argument("--yes", action="store_true", help="write 时跳过确认")
    parser.add_argument("--rebuild", action="store_true", help="write 时先清空再重建（带快照）")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stderr)],
    )

    if args.command == "scan":
        try:
            config = load_config(project_root=PROJECT_ROOT)
        except ConfigError as exc:
            print(f"配置错误: {exc}")
            return 1
        return asyncio.run(cmd_scan(config))
    if args.command == "apply":
        data_dir = Path(os.getenv("DATA_DIR", "data")).resolve()
        return cmd_apply(data_dir)
    try:
        config = load_config(project_root=PROJECT_ROOT)
    except ConfigError as exc:
        print(f"配置错误: {exc}")
        print("请在 .env 中填好 API_ID / API_HASH。")
        return 1
    return asyncio.run(cmd_write(config, assume_yes=args.yes, rebuild=args.rebuild))


if __name__ == "__main__":
    raise SystemExit(main())
