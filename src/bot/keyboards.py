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
    ) -> types.InlineKeyboardMarkup | None:
        """Build inline keyboard for copying commands and optional HITL approval of dangerous commands."""
        has_dangerous = bool(dangerous_commands)
        if not fix_commands and not has_dangerous:
            return None
        builder = InlineKeyboardBuilder()
        if fix_commands:
            builder.button(text="📋 Скопировать команды", callback_data=f"copy_cmds_{message_id}")
        if has_dangerous:
            builder.button(text="✅ Подтвердить", callback_data=f"approve_cmd_{message_id}")
            builder.button(text="❌ Отклонить", callback_data=f"reject_cmd_{message_id}")
        if fix_commands and has_dangerous:
            builder.adjust(1, 2)
        elif has_dangerous:
            builder.adjust(2)
        else:
            builder.adjust(1)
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
