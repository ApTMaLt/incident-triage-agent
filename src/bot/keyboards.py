"""Inline keyboard builders for Telegram bot interactions."""

from aiogram import types
from aiogram.utils.keyboard import InlineKeyboardBuilder


class KeyboardFactory:
    """Builds inline keyboards for Telegram bot messages."""

    @staticmethod
    def build_copy_keyboard(
        message_id: int,
        fix_commands: list[str],
        dangerous_commands: list[str] | None = None,
        include_feedback: bool = False,
    ) -> types.InlineKeyboardMarkup | None:
        """Build inline keyboard for copying commands, optional HITL approval, and feedback."""
        has_dangerous = bool(dangerous_commands)
        if not fix_commands and not has_dangerous and not include_feedback:
            return None
        builder = InlineKeyboardBuilder()
        rows: list[int] = []
        if fix_commands:
            builder.button(text="📋 Скопировать команды", callback_data=f"copy_cmds_{message_id}")
            rows.append(1)
        if has_dangerous:
            builder.button(text="✅ Подтвердить", callback_data=f"approve_cmd_{message_id}")
            builder.button(text="❌ Отклонить", callback_data=f"reject_cmd_{message_id}")
            rows.append(2)
        if include_feedback:
            builder.button(text="👍 Помогло", callback_data=f"fb_ok_{message_id}")
            builder.button(text="📝 + Черновик", callback_data=f"fb_draft_{message_id}")
            rows.append(2)
        builder.adjust(*rows)
        return builder.as_markup()

    @staticmethod
    def build_approval_keyboard(message_id: int) -> types.InlineKeyboardMarkup:
        """Build inline approve/reject buttons for dangerous commands."""
        builder = InlineKeyboardBuilder()
        builder.button(text="✅ Подтвердить", callback_data=f"approve_cmd_{message_id}")
        builder.button(text="❌ Отклонить", callback_data=f"reject_cmd_{message_id}")
        builder.adjust(2)
        return builder.as_markup()


keyboard_factory = KeyboardFactory()
build_copy_keyboard = keyboard_factory.build_copy_keyboard
build_approval_keyboard = keyboard_factory.build_approval_keyboard
