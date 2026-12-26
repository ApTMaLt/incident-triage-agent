"""Service topology and TCP socket probe commands router (/services, /probe, /check)."""

import asyncio

from aiogram import Router, types
from aiogram.enums import ParseMode
from aiogram.filters import Command

from src.agent.tools import check_service_health
from src.bot.api_client import get_api_client
from src.bot.handlers.incident import incident_bot_service
from src.core.enums import ServiceStatus
from src.core.service_registry import service_registry

router = Router(name="service_commands")


@router.message(Command("services"))
async def handle_list_services(message: types.Message):
    """Handle /services command (equivalent to GET /api/v1/services)."""
    services = sorted(service_registry.registered_services)
    lines = [f"• `{svc}` (порты: `{service_registry.get_service_ports(svc)}`)" for svc in services]
    text = (
        "🌐 *Зарегистрированные сервисы инфраструктуры (Топология):*\n"
        "━━━━━━━━━━━━━━━━━━━━━━\n"
        + "\n".join(lines)
        + "\n━━━━━━━━━━━━━━━━━━━━━━\n"
        "💡 Для проверки сокета отправьте: `/probe <сервис>` (например, `/probe postgresql`)"
    )
    await message.answer(text, parse_mode=ParseMode.MARKDOWN)


@router.message(Command("probe"))
@router.message(Command("check"))
async def handle_probe_service(message: types.Message):
    """Handle /probe and /check commands (equivalent to GET /api/v1/services/{service}/health)."""
    arg = incident_bot_service.extract_command_args(message)
    if not arg:
        available = ", ".join(f"`{svc_name}`" for svc_name in sorted(service_registry.registered_services))
        await message.answer(
            f"⚠️ Укажите имя сервиса для проверки сокета.\n\n"
            f"Пример: `/probe postgresql` или `/probe kafka`\n\n"
            f"Доступные сервисы: {available}",
            parse_mode=ParseMode.MARKDOWN,
        )
        return

    canonical = service_registry.resolve_canonical_name(arg)
    if not canonical:
        available = ", ".join(f"`{svc_name}`" for svc_name in sorted(service_registry.registered_services))
        await message.answer(
            f"❌ Сервис `{arg}` не найден в реестре топологии.\n\nДоступные: {available}",
            parse_mode=ParseMode.MARKDOWN,
        )
        return

    api_client = get_api_client()
    if api_client is not None:
        res = await api_client.probe_service(canonical)
    else:
        loop = asyncio.get_running_loop()
        res = await loop.run_in_executor(None, lambda: check_service_health(canonical))
    status_icon = "🟢" if res.get("status") == ServiceStatus.HEALTHY else "🔴"
    host = res.get("host", "127.0.0.1")
    port = res.get("port", "N/A")
    state = res.get("socket_state", "UNKNOWN")
    msg = res.get("message", "")

    text = (
        f"{status_icon} *Результат диагностики сокета: `{canonical}`*\n"
        f"━━━━━━━━━━━━━━━━━━━━━━\n"
        f"• *Статус:* `{res.get('status', 'UNKNOWN')}`\n"
        f"• *Цель:* `{host}:{port}`\n"
        f"• *Состояние сокета:* `{state}`\n"
        f"• *Диагностика:* {msg}\n"
        f"━━━━━━━━━━━━━━━━━━━━━━\n"
        f"💡 Аналог в API: `GET /api/v1/services/{canonical}/health`"
    )
    await message.answer(text, parse_mode=ParseMode.MARKDOWN)
