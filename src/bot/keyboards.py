"""Inline keyboard builders for Telegram bot interactions."""

from aiogram import types
from aiogram.utils.keyboard import InlineKeyboardBuilder


class KeyboardFactory:
    """Builds inline keyboards for Telegram bot messages."""

    @staticmethod
    def build_copy_keyboard(message_id: int, fix_commands: list[str]) -> types.InlineKeyboardMarkup | None:
        """Build inline keyboard button for one-click mobile command copying."""
        if not fix_commands:
            return None
        builder = InlineKeyboardBuilder()
        builder.button(text="📋 Скопировать команды", callback_data=f"copy_cmds_{message_id}")
        builder.adjust(1)
        return builder.as_markup()


keyboard_factory = KeyboardFactory()
build_copy_keyboard = keyboard_factory.build_copy_keyboard
